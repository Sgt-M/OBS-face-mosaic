#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

struct face_box {
	float x1, y1, x2, y2; /* normalized 0..1, origin top-left */
	float conf;
};

enum class model_kind { yunet, yolo_face, yolo26, yolo26_raw };

/* Geometry of the letterboxed detection render target. */
struct scan_geom {
	int rt_w = 0, rt_h = 0;   /* detection render-target size (px) */
	int src_w = 0, src_h = 0; /* source frame size the letterbox was made from */
	float scale = 1.f;        /* src -> rt scale */
	float pad_x = 0.f, pad_y = 0.f; /* letterbox padding inside rt (px) */
};

#ifdef FACEMOSAIC_HARNESS
#include <cstdio>
#define fm_log(...)                                                              \
	do {                                                                       \
		printf(__VA_ARGS__);                                                 \
		printf("\n");                                                        \
	} while (0)
#else
#include <obs.h>
#define fm_log(fmt, ...) blog(LOG_INFO, "[face-mosaic-yolo26] " fmt, ##__VA_ARGS__)
#endif

// TRTX系DLLを起動時に先読み (plugin-main から呼ぶ)
void fm_prelaunch_trtx_dlls();

class FaceDetector {
public:
	/* provider: 0=CPU 1=DirectML 2=CUDA */
	bool init(const std::string &model_path_utf8, std::string &error,
		  int provider = 0, int cpu_threads = 4);
	void set_gpu_sel(int g) { gpu_sel_ = g; } /* 0=auto 1..N=adapter+1 */
	/* bumps when any instance switched provider: other instances must
	   rebuild their sessions so every live session matches the api table
	   currently selected (ORT binaries are per-provider DLLs) */
	static unsigned runtime_generation();
	unsigned runtime_gen() const { return rt_gen_; }
	void deinit();

	bool ready() const { return session != nullptr; }
	bool dml_active() const { return dml_active_; }
	bool cuda_active() const { return cuda_active_; }
	model_kind kind() const { return kind_; }
	int input_w() const { return in_w_; }
	int input_h() const { return in_h_; }

	/* bgra: u8 BGRA pixel data of an rt_w x rt_h letterboxed image. */
	std::vector<face_box> detect(const uint8_t *bgra, uint32_t linesize,
				     const scan_geom &g, float conf_thr);

private:
	/* env lives per-provider in detector.cpp (created after the ORT
	   binary for the provider is loaded; all kept alive because other
	   sessions may still reference an older one) */
	Ort::Env *env_ = nullptr; /* per-provider, owned in .cpp */
	int own_provider_ = -1;   /* which ORT binary owns our objects */
	unsigned rt_gen_ = 0;
	std::unique_ptr<Ort::SessionOptions> options;
	std::unique_ptr<Ort::Session> session;

	std::string in_name_;
	std::vector<std::string> out_names_;
	std::vector<const char *> in_ptrs_, out_ptrs_;
	std::vector<int64_t> in_shape_;

	model_kind kind_ = model_kind::yunet;
	int in_w_ = 0, in_h_ = 0;
	bool dml_active_ = false;
	bool cuda_active_ = false;
	int gpu_sel_ = 0; /* 0=auto, 1..N = DXGI adapter index+1 */
	std::vector<float> input_buf_;
};
