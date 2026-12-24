/* obs-face-mosaic-yolo26 - fast realtime face mosaic filter
 *
 * Performance design (target: stable 4K60):
 *   - GPU sources:  a single full-res mosaic shader pass (process_filter
 *     direct mode) + a small letterboxed scan render (320x320 / 640x640)
 *     staged to CPU for detection.  The graphics thread never touches a
 *     full-res frame on the CPU.
 *   - Detection runs on a worker thread at a reduced rate (every N frames).
 *     Results are tracked (IoU match + EMA smoothing + grace frames) so the
 *     mosaic stays smooth between detections.
 *   - CPU (async) sources get a light in-place pixelation on Y/UV planes;
 *     detection feed is a small box-downsample of the Y plane.
 */

#include "detector.hpp"

#include <obs-module.h>
#include <util/base.h>
#include <util/platform.h>

#include <atomic>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <dxgi1_6.h>
#pragma comment(lib, "dxgi.lib")
#endif

/* enumerate DX12-capable adapters for the GPU picker
   (gpu_sel: 0=auto/default, 1..N = adapter index+1) */
static std::vector<std::wstring> fm_gpu_names()
{
	std::vector<std::wstring> out;
#ifdef _WIN32
	IDXGIFactory1 *fac = nullptr;
	if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1),
				      (void **)&fac)))
		return out;
	for (UINT i = 0;; i++) {
		IDXGIAdapter1 *ad = nullptr;
		if (FAILED(fac->EnumAdapters1(i, &ad)))
			break;
		DXGI_ADAPTER_DESC1 d{};
		if (SUCCEEDED(ad->GetDesc1(&d)))
			out.push_back(d.Description);
		ad->Release();
	}
	fac->Release();
#endif
	return out;
}

#define MAX_BOXES 129 /* 128 rects + 1 count texel */
#define TRACK_GRACE 8
#define TRACK_ALPHA 0.55f

struct settings {
	std::string model_path; /* "" = bundled yunet */
	int mosaic_type;	  /* 0 pixelate, 1 blur */
	int block_size;
	float confidence;
	int inflate_pct;
	int detect_every;
	int max_faces; /* 1..MAX_BOXES-1 boxes sent to GPU */
	int model_sel; /* 0=n 1=s 2=m 3=x 4=x-fp16 (bundled) */
	bool sync_mode; /* detect inline on graphics thread */
	int provider_sel; /* 0=CPU 1=DirectML 2=CUDA 3=TRTX */
	int gpu_sel;      /* 0=auto, 1..N=DXGI adapter index+1 */
	int cpu_threads;
};

struct track {
	face_box box;
	int miss = 0;
};

struct face_mosaic_data {
	obs_source_t *context = nullptr;

	std::mutex settings_mutex;
	settings st;
	std::atomic<bool> model_dirty{true};
	std::atomic<int> model_status{0}; /* 0 pending 1 ready 2 failed */
	bool trtx_failed = false; /* engine build failed this session */
	bool effects_tried = false;

	/* detector: touched by worker only */
	FaceDetector det;
	std::thread worker;
	std::mutex work_mtx;
	std::condition_variable cv;
	bool work_pending = false;
	bool quit = false;
	std::vector<uint8_t> buf_a; /* filled by render thread */
	std::vector<uint8_t> buf_b; /* owned by worker while busy */
	uint32_t buf_b_linesize = 0;
	scan_geom geom_b{};
	std::atomic<bool> worker_busy{false};
	uint64_t sub_count = 0; /* diagnostics: submits fired */

	std::vector<track> tracks; /* worker only */

	std::mutex box_mutex;
	std::vector<face_box> display_boxes;

	/* GPU resources (render thread only) */
	gs_effect_t *fx_pixelate = nullptr;
	gs_effect_t *fx_blur = nullptr;
	gs_texture_t *box_tex = nullptr;
	gs_texrender_t *scan_tr = nullptr;
	gs_stagesurf_t *stage = nullptr;
	int stage_w = 0, stage_h = 0;
	bool stage_pending = false;
	scan_geom staged_geom{};
	std::vector<uint8_t> map_tmp;
	uint64_t frame_no = 0;

	/* stats */
	uint64_t t_last_report = 0;
	double rend_us = 0.0;
	uint64_t pack_last_n = 0;
	uint64_t infer_count_since = 0;
	uint64_t frame_since = 0;
	double infer_ms_since = 0.0;
	std::mutex stat_mtx;
};

/* ------------------------------------------------------------------ */
/* tracking                                                            */
/* ------------------------------------------------------------------ */

static float box_iou(const face_box &a, const face_box &b)
{
	float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
	float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
	float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
	float ua = (a.x2 - a.x1) * (a.y2 - a.y1) +
		   (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
	return ua > 0.f ? inter / ua : 0.f;
}

static std::vector<face_box> track_update(std::vector<track> &tracks,
					  const std::vector<face_box> &dets)
{
	std::vector<bool> used(tracks.size(), false);

	for (const auto &d : dets) {
		int best = -1;
		float best_iou = 0.3f;
		for (size_t i = 0; i < tracks.size(); i++) {
			if (used[i])
				continue;
			float v = box_iou(d, tracks[i].box);
			if (v > best_iou) {
				best_iou = v;
				best = (int)i;
			}
		}
		if (best >= 0) {
			track &t = tracks[best];
			t.box.x1 = TRACK_ALPHA * d.x1 + (1 - TRACK_ALPHA) * t.box.x1;
			t.box.y1 = TRACK_ALPHA * d.y1 + (1 - TRACK_ALPHA) * t.box.y1;
			t.box.x2 = TRACK_ALPHA * d.x2 + (1 - TRACK_ALPHA) * t.box.x2;
			t.box.y2 = TRACK_ALPHA * d.y2 + (1 - TRACK_ALPHA) * t.box.y2;
			t.box.conf = d.conf;
			t.miss = 0;
			used[best] = true;
		} else {
			tracks.push_back({d, 0});
			used.push_back(true);
		}
	}

	std::vector<track> next;
	for (auto &t : tracks) {
		if (t.miss == 0 && used[&t - tracks.data()])
			next.push_back(t);
		else if (++t.miss <= TRACK_GRACE)
			next.push_back(t);
	}
	tracks.swap(next);

	std::vector<face_box> out;
	out.reserve(tracks.size());
	for (auto &t : tracks)
		out.push_back(t.box);
	return out;
}

/* ------------------------------------------------------------------ */
/* worker thread                                                       */
/* ------------------------------------------------------------------ */

/* rebuild the detector session. Must run on whichever thread
   performs inference for the current mode: the render thread when
   sync_mode is on (its inline detect() must never race a
   session/api-table swap happening on the worker), the worker
   otherwise. Cross-thread rebuilds were the provider-switch crash. */
static void do_load_model(face_mosaic_data *fd, bool render_side)
{
	bool sync_now;
	{
		std::lock_guard<std::mutex> lk(fd->settings_mutex);
		sync_now = fd->st.sync_mode != 0;
	}
	/* render_side callers were removed: only the worker builds
	   (see worker predicate). sync_now kept for future use. */
	(void)render_side;
	(void)sync_now;
	std::string err;
		if (fd->model_dirty.exchange(false)) {
			std::string path;
			{
				std::lock_guard<std::mutex> lk(fd->settings_mutex);
				path = fd->st.model_path;
			}
			if (path.empty()) {
				static const char *sel[5] = {
					"models/yolo26n-face.onnx",
					"models/yolo26s-face.onnx",
					"models/yolo26m-face.onnx",
					"models/yolo26x-face.onnx",
					"models/yolo26x-face-fp16.onnx"};
				int which;
				{
					std::lock_guard<std::mutex> lk(
						fd->settings_mutex);
					which = fd->st.model_sel;
				}
				char *mf = obs_module_file(sel[which]);
				path = mf ? mf : "";
				bfree(mf);
			}
			int prov;
			int thr;
			int gpu;
			{
				std::lock_guard<std::mutex> lk(
					fd->settings_mutex);
				prov = fd->st.provider_sel;
				thr = fd->st.cpu_threads;
				gpu = fd->st.gpu_sel;
			}
			fd->det.set_gpu_sel(gpu);
			bool ok = false;
			if (!path.empty()) {
				int prov_eff = (prov == 3 && fd->trtx_failed) ? 1
							 : prov;
				/* execution-context creation can fail
				   transiently inside a live D3D11 graphics
				   process: retry with backoff before giving
				   up (engine itself usually builds fine). */
				for (int attempt = 0; attempt < 3 && !ok; attempt++) {
					if (attempt) {
						os_sleep_ms(prov_eff == 3 ? 1500
									: 500);
						err.clear();
					}
					ok = fd->det.init(path, err, prov_eff,
							  thr);
				}
				if (!ok && prov_eff == 3) {
					fm_log("TensorRT-RTX unavailable (%s):"
					       " using DirectML this session",
					       err.c_str());
					fd->trtx_failed = true;
					err.clear();
					ok = fd->det.init(path, err, 1, thr);
				}
			}
			if (ok) {
				fd->model_status = 1;
			} else {
				fd->model_status = 2;
				if (!path.empty())
					fm_log("model load failed: %s (%s)",
					       err.c_str(), path.c_str());
			}
		}
}

static void worker_main(face_mosaic_data *fd)
{
	std::string err;
	auto load_model = [&](bool render_side) {
		do_load_model(fd, render_side);
	};

	


	for (;;) {
		/* handles first load and later model switches
		   (exchange-guarded, cheap when not dirty) */
		load_model(false);
		if (fd->quit)
			return;

		{
			std::unique_lock<std::mutex> lock(fd->work_mtx);
			fd->cv.wait(lock, [fd] {
				bool sync_now;
				{
					std::lock_guard<std::mutex> slk(
						fd->settings_mutex);
					sync_now = fd->st.sync_mode != 0;
				}
				/* builds run on the worker even in sync mode:
				   an ORT/TRTX session build on the render
				   thread interleaved heap work in other OBS
				   subsystems and crashed OBS (2026-11-27 dump
				   AudioSes.dll). Render just skips infer
				   until the session is ready. */
				(void)sync_now;
				return fd->work_pending || fd->quit ||
				       fd->model_dirty.load();
			});
			load_model(false); /* apply switch */
			/* another instance may have switched the ORT
			   provider globally: rebuild so our session always
			   matches the api table currently in effect */
			if (fd->det.runtime_gen() !=
			    FaceDetector::runtime_generation())
				load_model(false);
			if (fd->quit)
				return;
			if (!fd->work_pending)
				continue; /* model reload wakeup */
			fd->work_pending = false;
		}

		if (fd->model_status != 1) {
			load_model(false);
			fd->worker_busy = false;
			continue;
		}

		settings st;
		{
			std::lock_guard<std::mutex> lk(fd->settings_mutex);
			st = fd->st;
		}uint64_t t0 = os_gettime_ns();
std::vector<face_box> dets = fd->det.detect(
			fd->buf_b.data(), fd->buf_b_linesize, fd->geom_b,
			st.confidence);
		double ms = (os_gettime_ns() - t0) / 1e6;

		std::vector<face_box> boxes = track_update(fd->tracks, dets);
		{
			std::lock_guard<std::mutex> lk(fd->box_mutex);
			fd->display_boxes.swap(boxes);
		}
		{
			std::lock_guard<std::mutex> lk(fd->stat_mtx);
			fd->infer_count_since++;
			fd->infer_ms_since += ms;
		}

		fd->worker_busy = false;
	}
}

/* submit a staged buffer to the worker (render thread) */
static void submit_scan(face_mosaic_data *fd, const scan_geom &g,
			const uint8_t *data, uint32_t linesize)
{
	std::lock_guard<std::mutex> lock(fd->work_mtx);
	if (fd->worker_busy)
		return; /* drop, worker still on an older frame */
	size_t bytes = (size_t)linesize * g.rt_h;
	fd->buf_a.resize(bytes);
	memcpy(fd->buf_a.data(), data, bytes);
	fd->geom_b = g;
	fd->buf_b_linesize = linesize;
	/* swap for zero-copy handoff */
	fd->buf_b.swap(fd->buf_a);
	fd->work_pending = true;
	fd->worker_busy = true;
	fd->sub_count++;
	fd->cv.notify_one();
}

/* ------------------------------------------------------------------ */
/* settings helpers                                                    */
/* ------------------------------------------------------------------ */

static settings read_settings(face_mosaic_data *fd)
{
	std::lock_guard<std::mutex> lk(fd->settings_mutex);
	return fd->st;
}

static void load_settings_into(face_mosaic_data *fd, obs_data_t *s)
{
	std::lock_guard<std::mutex> lk(fd->settings_mutex);
	const char *mp = obs_data_get_string(s, "model_path");
	fd->st.model_path = mp ? mp : "";
	fd->st.mosaic_type = (int)obs_data_get_int(s, "mosaic_type");
	fd->st.block_size = (int)obs_data_get_int(s, "block_size");
	fd->st.confidence = (float)obs_data_get_double(s, "confidence");
	fd->st.inflate_pct = (int)obs_data_get_int(s, "inflate");
	fd->st.detect_every =
			std::max(1, (int)obs_data_get_int(s, "detect_every"));
	fd->st.max_faces = std::min(MAX_BOXES - 1,
				std::max(1, (int)obs_data_get_int(s, "max_faces")));
	fd->st.model_sel = std::min(4, std::max(0,
				(int)obs_data_get_int(s, "model_sel")));
	fd->st.sync_mode = obs_data_get_bool(s, "sync_mode");
	fd->st.provider_sel = std::min(3, std::max(0,
				(int)obs_data_get_int(s, "provider_sel")));
	fd->st.gpu_sel = std::max(0, (int)obs_data_get_int(s, "gpu_sel"));
	fd->st.cpu_threads = std::min(16, std::max(1,
				(int)obs_data_get_int(s, "cpu_threads")));
	fm_log("settings: sync_mode=%d", (int)fd->st.sync_mode);
	fm_log("settings: max_faces=%d model_sel=%d", fd->st.max_faces,
	       fd->st.model_sel);
}

/* ------------------------------------------------------------------ */
/* GPU render path                                                     */
/* ------------------------------------------------------------------ */

static void ensure_scan_rt(face_mosaic_data *fd, int w, int h)
{
	if (fd->stage && fd->stage_w == w && fd->stage_h == h)
		return;

	if (fd->scan_tr) {
		gs_texrender_destroy(fd->scan_tr);
		fd->scan_tr = nullptr;
	}
	if (fd->stage) {
		gs_stagesurface_destroy(fd->stage);
		fd->stage = nullptr;
	}

	const enum gs_color_format fmt = gs_get_format_from_space(GS_CS_SRGB);
	fd->scan_tr = gs_texrender_create(fmt, GS_ZS_NONE);
	fd->stage = gs_stagesurface_create(w, h, fmt);
	fd->stage_w = w;
	fd->stage_h = h;
	fd->stage_pending = false;
}

static void ensure_effects(face_mosaic_data *fd);

static void ensure_box_tex(face_mosaic_data *fd)
{
	if (!fd->box_tex)
		fd->box_tex = gs_texture_create(MAX_BOXES, 1, GS_RGBA32F, 1,
						nullptr, GS_DYNAMIC);
}

/* 2026-12-24: obs_source_default_render() on a frameless / mid-reconnect
   target can call through NULL inside libobs (graphics-thread c0000005 at
   0x0 the moment the filter was first enabled on 'srtla'). Keep the scan
   render in a helper with no C++ objects needing unwind so SEH can guard
   it; on AV we just skip this frame's scan texture. */
static bool mosaic_scan_render(face_mosaic_data *fd, obs_source_t *target,
			       uint32_t w, uint32_t h, int rt_w, int rt_h,
			       int nw, int nh, int x, int y)
{
	gs_texrender_reset(fd->scan_tr);
	if (!gs_texrender_begin_with_color_space(fd->scan_tr, rt_w, rt_h,
						 GS_CS_SRGB))
		return false;

	struct vec4 bg;
	vec4_set(&bg, 114.f / 255.f, 114.f / 255.f, 114.f / 255.f, 1.f);
	gs_clear(GS_CLEAR_COLOR, &bg, 0.f, 0);

	gs_viewport_push();
	gs_projection_push();
	gs_blend_state_push();

	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_set_viewport(x, y, nw, nh);
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

	/* 2026-12-24: only the nested render can AV (frameless target);
	   keep the gs_*push/pop OUTSIDE the __try so the graphics state
	   stack is always unwound — an AV between push and pop used to
	   leak viewport/projection/blend state every frame (rapid
	   flicker async, black screen in sync mode). */
	bool ok = true;
	__try {
		obs_source_default_render(target);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		ok = false;
		static bool logged = false;
		if (!logged) {
			fm_log("scan render AV guarded (target frameless?)");
			logged = true;
		}
	}

	gs_blend_state_pop();
	gs_projection_pop();
	gs_viewport_pop();
	gs_texrender_end(fd->scan_tr);

	if (ok)
		gs_stage_texture(fd->stage,
				 gs_texrender_get_texture(fd->scan_tr));
	return ok;
}

static void face_mosaic_render(void *data, gs_effect_t *effect)
{
	face_mosaic_data *fd = (face_mosaic_data *)data;
	(void)effect;

	ensure_effects(fd);

	obs_source_t *target = obs_filter_get_target(fd->context);
	if (!target) {
		obs_source_skip_video_filter(fd->context);
		return;
	}

	/* 2026-12-23: hw_decode (NVDEC/texture) ffmpeg sources report
	   base width/height == 0 (the base size is only populated for
	   CPU-frame sources), which killed the scan gate below and meant
	   NO detection ever ran on texture sources (display capture was
	   fine: WGC sets the base size). Fall back to the CURRENT size —
	   the render callback only runs after the source rendered, so it
	   is valid here. */
	uint32_t w = obs_source_get_base_width(target);
	uint32_t h = obs_source_get_base_height(target);
	if (!w || !h) {
		w = obs_source_get_width(target);
		h = obs_source_get_height(target);
	}

	fd->frame_no++;
	{
		std::lock_guard<std::mutex> lk(fd->stat_mtx);
		fd->frame_since++;
	}
	if ((fd->frame_no % 600) == 0) {
		const char *nm = fd->context
			? obs_source_get_name(fd->context) : "?";
		fm_log("tick TEX [%s]: frame=%llu busy=%d boxes=%d"
		       " status=%d sub=%llu wh=%ux%u tr=%d st=%d",
		       nm, (unsigned long long)fd->frame_no,
		       (int)fd->worker_busy.load(),
		       (int)fd->display_boxes.size(),
		       fd->model_status.load(),
		       (unsigned long long)fd->sub_count, w, h,
		       fd->scan_tr != nullptr, fd->stage != nullptr);
	}

	uint64_t rend_t0 = os_gettime_ns();

	/* 1. harvest previous frame's staged scan */
	if (fd->stage_pending && fd->stage) {
		uint8_t *sdata = nullptr;
		uint32_t slinesize = 0;
		if (gs_stagesurface_map(fd->stage, &sdata, &slinesize)) {
			if (!fd->worker_busy)
				submit_scan(fd, fd->staged_geom, sdata,
					    slinesize);
			gs_stagesurface_unmap(fd->stage);
		}
		fd->stage_pending = false;
	}

	const settings st = read_settings(fd);
	const int status = fd->model_status.load();

	/* 2. schedule a new scan every detect_every frames */
	if (status == 1 && w && h &&
	    (fd->frame_no % (uint64_t)st.detect_every) == 0) {
		int rt_w = fd->det.input_w(), rt_h = fd->det.input_h();
		ensure_scan_rt(fd, rt_w, rt_h);

		if (fd->scan_tr && fd->stage) {
			float scale = std::min((float)rt_w / (float)w,
					       (float)rt_h / (float)h);
			int nw = (int)(w * scale);
			int nh = (int)(h * scale);
			int x = (rt_w - nw) / 2;
			int y = (rt_h - nh) / 2;

			const enum gs_color_format fmt =
				gs_get_format_from_space(GS_CS_SRGB);

			mosaic_scan_render(fd, target, w, h, rt_w, rt_h,
					   nw, nh, x, y);
				scan_geom g2 = {rt_w, rt_h, (int)w,
						(int)h, scale, (float)x,
						(float)y};
				if (st.sync_mode && !fd->worker_busy &&
				    fd->det.ready()) {
					if (fd->model_dirty.load()) {
						std::lock_guard<std::mutex>
							wl(fd->work_mtx);
						fd->cv.notify_one();
					}
					/* same-frame: D3D11 immediate-
					   context Map syncs the GPU copy,
					   then infer inline */
					uint8_t *sd = nullptr;
					uint32_t sline = 0;
					uint64_t t0 = os_gettime_ns();
					if (gs_stagesurface_map(
						    fd->stage, &sd,
						    &sline)) {
						std::vector<uint8_t> cp(
							(size_t)sline *
							rt_h);
						memcpy(cp.data(), sd,
						       cp.size());
						gs_stagesurface_unmap(
							fd->stage);
						auto dets = fd->det.detect(
							cp.data(), sline,
							g2, st.confidence);
						double ms =
							(os_gettime_ns() -
								 t0) /
							1e6;
						std::lock_guard<std::mutex>
							bk(fd->box_mutex);
						fd->display_boxes =
							std::move(dets);
						std::lock_guard<std::mutex>
							sk(fd->stat_mtx);
						fd->infer_count_since++;
						fd->infer_ms_since += ms;
					}
					fd->stage_pending = false;
				} else {
					fd->staged_geom = g2;
					fd->stage_pending = true;
				}
			(void)fmt;
		}
	}

	/* 3. full-res mosaic pass */
	std::vector<face_box> boxes;
	{
		std::lock_guard<std::mutex> lk(fd->box_mutex);
		boxes = fd->model_status == 2 ? std::vector<face_box>{}
					      : fd->display_boxes;
	}

	const enum gs_color_space preferred_spaces[] = {
		GS_CS_SRGB,
		GS_CS_SRGB_16F,
		GS_CS_709_EXTENDED,
	};
	const enum gs_color_space source_space = obs_source_get_color_space(
		target, OBS_COUNTOF(preferred_spaces), preferred_spaces);

	if (source_space == GS_CS_709_EXTENDED) {
		/* v1: skip HDR sources (same policy as OBS mask filter) */
		obs_source_skip_video_filter(fd->context);
		return;
	}

	gs_effect_t *fx = (st.mosaic_type == 1) ? fd->fx_blur : fd->fx_pixelate;
	if (!fx) {
		obs_source_skip_video_filter(fd->context);
		return;
	}

	const enum gs_color_format format = gs_get_format_from_space(source_space);
	if (!obs_source_process_filter_begin_with_color_space(
		    fd->context, format, source_space,
		    OBS_ALLOW_DIRECT_RENDERING))
		return;

	/* pack boxes into a 129x1 float texture (x1,y1,x2,y2 per texel;
	   texel 128.z = count) */
	float px[MAX_BOXES * 4] = {0};
	int n = 0;
	for (const auto &b : boxes) {
		if (n >= st.max_faces)
			break;
		float mx = (b.x2 - b.x1) * (st.inflate_pct / 100.f);
		float my = (b.y2 - b.y1) * (st.inflate_pct / 100.f);
		px[n * 4 + 0] = std::max(0.f, b.x1 - mx) * (float)w;
		px[n * 4 + 1] = std::max(0.f, b.y1 - my) * (float)h;
		px[n * 4 + 2] = std::min(1.f, b.x2 + mx) * (float)w;
		px[n * 4 + 3] = std::min(1.f, b.y2 + my) * (float)h;
		n++;
	}
	px[(MAX_BOXES - 1) * 4 + 2] = (float)n;
	fd->pack_last_n = (uint64_t)n;

	ensure_box_tex(fd);
	if (fd->box_tex) {
		gs_texture_set_image(fd->box_tex, (const uint8_t *)px,
				     MAX_BOXES * 4 * sizeof(float), false);
		if (gs_eparam_t *p = gs_effect_get_param_by_name(fx, "box_tex"))
			gs_effect_set_texture(p, fd->box_tex);
	}
	if (gs_eparam_t *p = gs_effect_get_param_by_name(fx, "block"))
		gs_effect_set_float(p, (float)std::max(4, st.block_size));
	if (gs_eparam_t *p = gs_effect_get_param_by_name(fx, "rt_size")) {
		struct vec4 sz;
		vec4_set(&sz, (float)w, (float)h, 0.f, 0.f);
		gs_effect_set_vec4(p, &sz);
	}

	obs_source_process_filter_end(fd->context, fx, w, h);

	fd->rend_us += (double)(os_gettime_ns() - rend_t0) / 1000.0;

	/* stats */
	uint64_t now = os_gettime_ns();
	if (!fd->t_last_report)
		fd->t_last_report = now;
	if (now - fd->t_last_report > 5ull * 1000 * 1000 * 1000) {
		uint64_t cnt, fr;
		double ms;
		{
			std::lock_guard<std::mutex> lk(fd->stat_mtx);
			cnt = fd->infer_count_since;
			ms = fd->infer_ms_since;
			fr = fd->frame_since;
			fd->infer_count_since = 0;
			fd->infer_ms_since = 0.0;
			fd->frame_since = 0;
		}
		double fps = (now - fd->t_last_report) / 1e9;
		fm_log("GPU path [%s %p]: %.1f fps render, %.2f ms/frame, detect %.1f/s, infer avg %.1f ms, %zu detected / %llu drawn",
		       obs_source_get_name(fd->context), (void *)fd,
		       (double)fr / fps, fr ? fd->rend_us / fr / 1000.0 : 0.0,
		       (double)cnt / fps, cnt ? ms / cnt : 0.0, boxes.size(),
		       (unsigned long long)fd->pack_last_n);
		fd->rend_us = 0.0;
		fd->t_last_report = now;
	}
}

static enum gs_color_space
face_mosaic_get_color_space(void *data, size_t count,
			    const enum gs_color_space *preferred_spaces)
{
	(void)data;
	const enum gs_color_space potential_spaces[] = {
		GS_CS_SRGB,
		GS_CS_SRGB_16F,
	};

	for (size_t i = 0; i < count; i++) {
		const enum gs_color_space c = preferred_spaces[i];
		for (enum gs_color_space space : potential_spaces) {
			if (space == c)
				return space;
		}
	}
	return GS_CS_SRGB;
}

/* ------------------------------------------------------------------ */
/* CPU (async source) fallback path                                    */
/* ------------------------------------------------------------------ */

static void pixelate_plane(uint8_t *plane, uint32_t linesize, int pw, int ph,
			   int bx1, int by1, int bx2, int by2, int block)
{
	for (int by = by1; by < by2; by += block) {
		int bh = std::min(block, by2 - by);
		for (int bx = bx1; bx < bx2; bx += block) {
			int bw = std::min(block, bx2 - bx);
			unsigned sum = 0;
			for (int y = by; y < by + bh; y++) {
				const uint8_t *row = plane + (size_t)y * linesize;
				for (int x = bx; x < bx + bw; x++)
					sum += row[x];
			}
			uint8_t avg = (uint8_t)(sum / (unsigned)(bw * bh));
			for (int y = by; y < by + bh; y++) {
				uint8_t *row = plane + (size_t)y * linesize;
				memset(row + bx, avg, bw);
			}
		}
	}
}

static void build_scan_from_y(uint8_t *dst, uint32_t dst_linesize,
			      const scan_geom &g, const uint8_t *yplane,
			      uint32_t y_linesize, int sw, int sh)
{
	/* letterbox fill 114 */
	for (int r = 0; r < g.rt_h; r++) {
		uint8_t *row = dst + (size_t)r * dst_linesize;
		for (int c = 0; c < g.rt_w; c++) {
			row[c * 4 + 0] = 114;
			row[c * 4 + 1] = 114;
			row[c * 4 + 2] = 114;
			row[c * 4 + 3] = 255;
		}
	}
	/* 2026-12-24 geometry fix: the copy region must be the SCALED
	   SOURCE size (sw*scale x sh*scale = nw x nh), not the square scan
	   target dims (rt_w/rt_h * scale). With rt_*scale a 16:9 source
	   (e.g. 1920x1080 -> scale .333) only copied a 213x213 top-left
	   sub-region into the 640x359 letterboxed area, squishing/ cropping
	   the frame so faces outside that corner were missed by the NV12
	   scan path. Bounds now match the TEX (viewport) path. */
	for (int r = 0; r < (int)(sh * g.scale) &&
	     r < g.rt_h - (int)g.pad_y; r++) {
		int sy = (int)(r / g.scale);
		if (sy >= sh)
			break;
		const uint8_t *srow = yplane + (size_t)sy * y_linesize;
		uint8_t *drow = dst + (size_t)(r + (int)g.pad_y) * dst_linesize +
				(size_t)g.pad_x * 4;
		for (int c = 0; c < (int)(sw * g.scale); c++) {
			int sx = (int)(c / g.scale);
			if (sx >= sw)
				break;
			uint8_t v = srow[sx];
			drow[c * 4 + 0] = v;
			drow[c * 4 + 1] = v;
			drow[c * 4 + 2] = v;
			drow[c * 4 + 3] = 255;
		}
	}
}

static struct obs_source_frame *
face_mosaic_filter_video(void *data, struct obs_source_frame *frame)
{
	face_mosaic_data *fd = (face_mosaic_data *)data;

	if (frame->format != VIDEO_FORMAT_NV12 &&
	    frame->format != VIDEO_FORMAT_I420)
		return frame;

	const settings st = read_settings(fd);
	const int status = fd->model_status.load();
	const uint32_t w = frame->width, h = frame->height;
	if (!w || !h) /* media-end / reconnect empty frame */
		return frame;

	fd->frame_no++;

	/* 2026-12-23 heartbeat: every 600 frames (~20 s at 30 fps) log the
	   pipeline state so the next hang/crash shows in the log whether
	   frames were flowing and whether the worker was stuck. */
	if ((fd->frame_no % 600) == 0) {
		const char *nm = fd->context
			? obs_source_get_name(fd->context) : "?";
		fm_log("tick NV12 [%s]: frame=%llu busy=%d boxes=%d"
		       " status=%d sub=%llu",
		       nm, (unsigned long long)fd->frame_no,
		       (int)fd->worker_busy.load(),
		       (int)fd->display_boxes.size(), status,
		       (unsigned long long)fd->sub_count);
	}

	/* schedule a scan from the Y plane */
	if (status == 1 && (fd->frame_no % (uint64_t)st.detect_every) == 0 &&
	    !fd->worker_busy) {
		int rt_w = fd->det.input_w(), rt_h = fd->det.input_h();
		scan_geom g{rt_w, rt_h, (int)w, (int)h, 1.f, 0.f, 0.f};
		float scale = std::min((float)rt_w / (float)w,
				       (float)rt_h / (float)h);
		int nw = (int)(w * scale), nh = (int)(h * scale);
		g.scale = scale;
		g.pad_x = (rt_w - nw) / 2.f;
		g.pad_y = (rt_h - nh) / 2.f;

		uint32_t ls = (rt_w * 4 + 63) & ~63u;
		fd->map_tmp.resize((size_t)ls * rt_h);
		build_scan_from_y(fd->map_tmp.data(), ls, g, frame->data[0],
				  frame->linesize[0], w, h);
		submit_scan(fd, g, fd->map_tmp.data(), ls);
	}

	/* apply mosaic in place */
	std::vector<face_box> boxes;
	{
		std::lock_guard<std::mutex> lk(fd->box_mutex);
		boxes = fd->model_status == 2 ? std::vector<face_box>{}
					      : fd->display_boxes;
	}
	if (boxes.empty())
		return frame;

	const bool nv12 = frame->format == VIDEO_FORMAT_NV12;

	for (const auto &b : boxes) {
		float mx = (b.x2 - b.x1) * (st.inflate_pct / 100.f);
		float my = (b.y2 - b.y1) * (st.inflate_pct / 100.f);
		int x1 = std::max(0, (int)((b.x1 - mx) * w));
		int y1 = std::max(0, (int)((b.y1 - my) * h));
		int x2 = std::min((int)w, (int)((b.x2 + mx) * w));
		int y2 = std::min((int)h, (int)((b.y2 + my) * h));
		if (x2 - x1 < 2 || y2 - y1 < 2)
			continue;

		int block = std::max(4, st.block_size);
		x1 &= ~1; y1 &= ~1; /* keep blocks on even rows for chroma */
		if (x1 + block > (int)w) x1 = std::max(0, (int)w - block);
		if (y1 + block > (int)h) y1 = std::max(0, (int)h - block);

		pixelate_plane(frame->data[0], frame->linesize[0], w, h,
			       x1, y1, x2, y2, block);

		int bx1 = x1 / 2, by1 = y1 / 2;
		int bx2 = x2 / 2, by2 = y2 / 2;
		int ub = std::max(2, block / 2);

		if (nv12) {
			/* UV interleaved: pixelate 2-byte pairs */
			for (int by = by1 & ~1; by < by2; by += ub) {
				int bh = std::min(ub, by2 - by);
				for (int bx = bx1 & ~1; bx < bx2; bx += ub) {
					int bw = std::min(ub, bx2 - bx);
					unsigned su = 0, sv = 0;
					for (int y = by; y < by + bh; y++) {
						const uint8_t *row = frame->data[1] +
							     (size_t)y * frame->linesize[1];
						for (int x = bx; x < bx + bw; x++) {
							su += row[x * 2];
							sv += row[x * 2 + 1];
						}
					}
					uint8_t au = su / (bw * bh), av = sv / (bw * bh);
					for (int y = by; y < by + bh; y++) {
						uint8_t *row = frame->data[1] +
							       (size_t)y * frame->linesize[1];
						for (int x = bx; x < bx + bw; x++) {
							row[x * 2] = au;
							row[x * 2 + 1] = av;
						}
					}
				}
			}
		} else {
			pixelate_plane(frame->data[1], frame->linesize[1],
				       w / 2, h / 2, bx1, by1, bx2, by2, ub);
			pixelate_plane(frame->data[2], frame->linesize[2],
				       w / 2, h / 2, bx1, by1, bx2, by2, ub);
		}
	}
	return frame;
}

/* ------------------------------------------------------------------ */
/* lifecycle / properties                                              */
/* ------------------------------------------------------------------ */

static const char *face_mosaic_get_name(void *)
{
	return obs_module_text("FaceMosaic");
}

static void ensure_effects(face_mosaic_data *fd)
{
	if (fd->effects_tried)
		return;
	fd->effects_tried = true;

	char efbuf[512] = {0};
	char *efp = efbuf;
	char *fp = obs_module_file("obs-face-mosaic-pixelate.effect");
	if (fp) {
		fd->fx_pixelate = gs_effect_create_from_file(fp, &efp);
		if (!fd->fx_pixelate)
			fm_log("pixelate effect load error: '%s'", efbuf);
		bfree(fp);
	}
	memset(efbuf, 0, sizeof(efbuf));
	efp = efbuf;
	char *fb = obs_module_file("obs-face-mosaic-blur.effect");
	if (fb) {
		fd->fx_blur = gs_effect_create_from_file(fb, &efp);
		if (!fd->fx_blur)
			fm_log("blur effect load error: '%s'", efbuf);
		bfree(fb);
	}
}

static void *face_mosaic_create(obs_data_t *settings, obs_source_t *source)
{
	face_mosaic_data *fd = new face_mosaic_data();
	fd->context = source;
	load_settings_into(fd, settings);

	fd->worker = std::thread(worker_main, fd);
	fm_log("filter created on source '%s' (%p)", obs_source_get_name(source), (void *)fd);
	return fd;
}

static void face_mosaic_destroy(void *data)
{
	face_mosaic_data *fd = (face_mosaic_data *)data;

	{
		std::lock_guard<std::mutex> lk(fd->work_mtx);
		fd->quit = true;
		fd->cv.notify_all();
	}
	if (fd->worker.joinable())
		fd->worker.join();

	/* filter video destroy runs on the graphics thread (deferred destroy) */
	if (fd->scan_tr)
		gs_texrender_destroy(fd->scan_tr);
	if (fd->stage)
		gs_stagesurface_destroy(fd->stage);
	if (fd->box_tex)
		gs_texture_destroy(fd->box_tex);
	if (fd->fx_pixelate)
		gs_effect_destroy(fd->fx_pixelate);
	if (fd->fx_blur)
		gs_effect_destroy(fd->fx_blur);
	fm_log("filter destroyed on source '%s' (%p)", fd->context ? obs_source_get_name(fd->context) : "?", (void *)fd);
	delete fd;
}

static void face_mosaic_update(void *data, obs_data_t *settings)
{
	face_mosaic_data *fd = (face_mosaic_data *)data;
	std::string prev;
	int prev_sel, prev_prov, prev_thr, prev_gpu;
	{
		std::lock_guard<std::mutex> lk(fd->settings_mutex);
		prev = fd->st.model_path;
		prev_sel = fd->st.model_sel;
		prev_prov = fd->st.provider_sel;
		prev_thr = fd->st.cpu_threads;
		prev_gpu = fd->st.gpu_sel;
	}
	load_settings_into(fd, settings);
	std::string now;
	int now_sel, now_prov, now_thr, now_gpu;
	{
		std::lock_guard<std::mutex> lk(fd->settings_mutex);
		now = fd->st.model_path;
		now_sel = fd->st.model_sel;
		now_prov = fd->st.provider_sel;
		now_thr = fd->st.cpu_threads;
		now_gpu = fd->st.gpu_sel;
	}

	bool wake = false;
	if (now != prev || now_sel != prev_sel || now_prov != prev_prov ||
	    now_thr != prev_thr || now_gpu != prev_gpu)
		fd->model_dirty = true, wake = true;
	else if (!fd->det.ready())
		fd->model_dirty = true, wake = true;
	if (wake) {
		std::lock_guard<std::mutex> lk(fd->work_mtx);
		fd->cv.notify_one();
	}
}

static obs_properties_t *face_mosaic_properties(void *)
{
	obs_properties_t *props = obs_properties_create();

	obs_property_t *mdl = obs_properties_add_list(
		props, "model_sel", obs_module_text("ModelSelect"),
		OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(mdl, obs_module_text("ModelN"), 0);
	obs_property_list_add_int(mdl, obs_module_text("ModelS"), 1);
	obs_property_list_add_int(mdl, obs_module_text("ModelM"), 2);
	obs_property_list_add_int(mdl, obs_module_text("ModelX"), 3);
	obs_property_list_add_int(mdl, obs_module_text("ModelXFp16"), 4);

	obs_properties_add_path(props, "model_path",
				obs_module_text("ModelPath"), OBS_PATH_FILE,
				"ONNX Files (*.onnx)", nullptr);

	obs_property_t *type = obs_properties_add_list(
		props, "mosaic_type", obs_module_text("MosaicType"),
		OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(type, obs_module_text("Pixelate"), 0);
	obs_property_list_add_int(type, obs_module_text("GaussianBlur"), 1);

	obs_property_t *prov = obs_properties_add_list(
		props, "provider_sel", obs_module_text("ProviderSel"),
		OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(prov, obs_module_text("ProviderCPU"), 0);
	obs_property_list_add_int(prov, obs_module_text("ProviderDML"), 1);
	obs_property_list_add_int(prov, obs_module_text("ProviderTRTX"), 3);

	obs_property_t *gpu = obs_properties_add_list(
		props, "gpu_sel", obs_module_text("GpuSel"),
		OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(gpu, obs_module_text("GpuAuto"), 0);
	{
		int i = 0;
		for (auto &n : fm_gpu_names()) {
			int need = WideCharToMultiByte(
				CP_UTF8, 0, n.c_str(), -1, nullptr, 0,
				nullptr, nullptr);
			if (need > 1) {
				std::vector<char> u8(need);
				WideCharToMultiByte(CP_UTF8, 0, n.c_str(),
					-1, u8.data(), need, nullptr,
					nullptr);
				obs_property_list_add_int(gpu, u8.data(),
						  (long long)(++i));
			}
		}
	}

	obs_properties_add_int_slider(props, "cpu_threads",
				      obs_module_text("CpuThreads"), 1, 16,
				      1);

	obs_properties_add_int(props, "block_size",
			       obs_module_text("BlockSize"), 4, 128, 1);
	obs_properties_add_float_slider(props, "confidence",
					obs_module_text("Confidence"), 0.1,
					0.95, 0.05);
	obs_properties_add_int(props, "inflate",
			       obs_module_text("InflateMargin"), 0, 100, 5);
	obs_properties_add_int(props, "detect_every",
			       obs_module_text("DetectEvery"), 1, 8, 1);
	obs_properties_add_int_slider(props, "max_faces",
				      obs_module_text("MaxFaces"), 1,
				      MAX_BOXES - 1, 1);
	obs_properties_add_bool(props, "sync_mode",
				obs_module_text("SyncMode"));

	return props;
}

static void face_mosaic_defaults(obs_data_t *s)
{
	obs_data_set_default_string(s, "model_path", "");
	obs_data_set_default_int(s, "model_sel", 0);
	obs_data_set_default_bool(s, "sync_mode", false);
	obs_data_set_default_int(s, "provider_sel", 0);
	obs_data_set_default_int(s, "gpu_sel", 0);
	obs_data_set_default_int(s, "cpu_threads", 4);
	obs_data_set_default_int(s, "mosaic_type", 0);
	obs_data_set_default_int(s, "block_size", 20);
	obs_data_set_default_double(s, "confidence", 0.5);
	obs_data_set_default_int(s, "inflate", 20);
	obs_data_set_default_int(s, "detect_every", 2);
	obs_data_set_default_int(s, "max_faces", 8);
}

struct obs_source_info face_mosaic_filter_info;

void init_face_mosaic_filter_info(void)
{
	struct obs_source_info *i = &face_mosaic_filter_info;
	memset(i, 0, sizeof(*i));
	i->id = "face_mosaic_yolo26_filter";
	i->type = OBS_SOURCE_TYPE_FILTER;
	i->output_flags = OBS_SOURCE_VIDEO;
	i->get_name = face_mosaic_get_name;
	i->create = face_mosaic_create;
	i->destroy = face_mosaic_destroy;
	i->update = face_mosaic_update;
	i->get_defaults = face_mosaic_defaults;
	i->get_properties = face_mosaic_properties;
	i->filter_video = face_mosaic_filter_video;
	i->video_render = face_mosaic_render;
	i->video_get_color_space = face_mosaic_get_color_space;
}
