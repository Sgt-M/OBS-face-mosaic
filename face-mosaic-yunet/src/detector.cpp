#include "detector.hpp"

	#ifdef FACEMOSAIC_HARNESS
#include <cstdlib>
static inline char *obs_module_file_stub(const char *) { return nullptr; }
#define obs_module_file(x) obs_module_file_stub(x)
static inline void bfree(void *p) { (void)p; }
#else
#include <obs-module.h>
#endif


#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <unordered_map>
#include <mutex>
#include <cstdlib>
#ifndef FACEMOSAIC_TAG
#define FACEMOSAIC_TAG "gen"
#endif
#include <cstring>

	#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <dxgi1_6.h>
#pragma comment(lib, "dxgi.lib")
#endif


/* ------------------------------------------------------------------ */
/* init / deinit                                                       */
/* ------------------------------------------------------------------ */

static std::string to_utf8(const std::wstring &w)
{
	int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0,
				    nullptr, nullptr);
	std::string s;
	s.resize(n > 1 ? n - 1 : 0);
	if (n > 1)
		WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n,
				    nullptr, nullptr);
	return s;
}

/* ------------------------------------------------------------------ */
/* per-provider ORT binaries, loaded side by side (renamed DLLs avoid
   the same-name-in-one-process limitation). All Ort:: calls dispatch
   through one global api table; the table is asserted while an
   instance creates or uses objects, and the switch mutex serialises
   everything that touches ORT.                                        */
/* ------------------------------------------------------------------ */
/* process-wide ORT lifecycle lock: both face-mosaic plugins host
   TRTX/CUDA on the SAME shared onnxruntime_cpu.dll instance, and
   per-dll mutexes cannot serialize across plugin dlls. A named
   kernel mutex does (same logon session). Re-acquirable on one
   thread like the recursive_mutex it replaces. */
struct NamedMutex {
	HANDLE h;
	/* 2026-11-29: yolo26側と同一修正。旧実装は非再帰 + h=NULL時は
	   無保護だった。本則を recursive_mutex に移行。 */
	std::recursive_mutex m;
	NamedMutex()
	{
		h = CreateMutexW(nullptr, FALSE,
				 L"Local\\obs-face-mosaic-ort-lock");
	}
	void lock()
	{
		m.lock();
		if (h)
			WaitForSingleObject(h, INFINITE);
	}
	void unlock()
	{
		if (h)
			ReleaseMutex(h);
		m.unlock();
	}
};
static NamedMutex g_ort_mtx;
static unsigned g_gen = 0;
static int g_provider_cur = -1;
/* 2026-11-29: provider==3(TRTX) に対して3要素は OOB だった
   (yolo26側で発覚した3日間のクラッシュ事件の同一バグ)。4に拡張。 */
static const OrtApi *g_table[4] = {nullptr, nullptr, nullptr, nullptr};

static bool load_named_dll(const std::wstring &dir, const wchar_t *file,
			   HMODULE &out, std::string &error)
{
	if (out)
		return true;
	if (dir.empty()) {
		out = LoadLibraryExW(file, nullptr,
				     LOAD_WITH_ALTERED_SEARCH_PATH);
	} else {
		/* official multi-runtime loading: register the private
		   directory, then search only app + user dirs (relative
		   paths and PATH pollution both avoided) */
		static std::wstring seen;
		if (seen.find(dir) == std::wstring::npos) {
			AddDllDirectory(dir.c_str());
			seen += dir + L";";
		}
		out = LoadLibraryExW(file, nullptr,
				     LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
					     LOAD_LIBRARY_SEARCH_USER_DIRS);
	}
	if (!out) {
		error = "ort runtime load failed (gle " +
			std::to_string(GetLastError()) +
			" at " + to_utf8(dir + L"\\" + file) +
			")";
		return false;
	}
	return true;
}

static const OrtApi *table_for(int provider, const std::wstring &rdir,
			       std::string &error)
{
	if (g_table[provider])
		return g_table[provider];
	const wchar_t *dir_sub =
		provider == 2 ? L"\\cuda"
		: provider == 1 ? L"\\dml"
				: L"\\cpu";
	const wchar_t *file =
		provider == 2 ? L"onnxruntime_cuda.dll"
		: provider == 3 ? L"onnxruntime_cpu.dll"
		: provider == 1 ? L"onnxruntime_dml.dll"
				: L"onnxruntime_cpu.dll";
	std::wstring dir;
	if (!rdir.empty()) {
		wchar_t full[4096];
		std::wstring d = rdir + dir_sub;
		if (GetFullPathNameW(d.c_str(), 4096, full, nullptr) > 0)
			dir = full;
		else
			dir = d;
	}
	static HMODULE mods[4] = {};
	if (!load_named_dll(dir, file, mods[provider], error))
		return nullptr;
	typedef const OrtApiBase *(*GetApiBaseFn)(void);
	auto fn = (GetApiBaseFn)GetProcAddress(mods[provider],
					       "OrtGetApiBase");
	if (!fn) {
		error = "OrtGetApiBase missing";
		return nullptr;
	}
	const OrtApi *api = nullptr;
	/* newest first: older vendored runtimes (the DML and
	   CUDA builds) may not know the latest API version */
	for (uint32_t v = ORT_API_VERSION; !api && v >= 18; v--)
		api = fn()->GetApi(v);
	if (!api) {
		error = "onnxruntime too old";
		FreeLibrary(mods[provider]);
		return nullptr;
	}
	if (!api) {
		error = "requested ORT API version unavailable";
		return nullptr;
	}
	g_table[provider] = api;
	return api;
}

/* plugin directory via our own DLL handle: obs_module_file() points at
   data/ in the OBS 33 layout and returns NULL for sibling dirs */
static std::wstring plugin_dir()
{
	HMODULE self = nullptr;
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
					GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				(LPCWSTR)&plugin_dir, &self))
		return L"";
	wchar_t buf[4096];
	DWORD n = GetModuleFileNameW(self, buf, 4096);
	if (!n || n >= 4096)
		return L"";
	std::wstring path(buf, n);
	size_t sep = path.find_last_of(L"\\/");
	return sep == std::wstring::npos ? L"" : path.substr(0, sep);
}

unsigned FaceDetector::runtime_generation()
{
	return g_gen;
}

/* LUID of DXGI adapter #idx packed as (low | high<<32): the value the
   DirectML EP wants in its device_id option. */
namespace {
struct fm_leaky_opts : Ort::SessionOptions {
	OrtSessionOptions *raw() const { return this->p_; }
};
}  // namespace

[[maybe_unused]]
static bool fm_dxgi_luid(int idx, unsigned long long &out)
{
#ifdef _WIN32
	IDXGIFactory1 *fac = nullptr;
	if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1),
				      (void **)&fac)))
		return false;
	IDXGIAdapter1 *ad = nullptr;
	bool ok = false;
	if (SUCCEEDED(fac->EnumAdapters1((UINT)idx, &ad))) {
		DXGI_ADAPTER_DESC1 d{};
		if (SUCCEEDED(ad->GetDesc1(&d))) {
			out = ((unsigned long long)d.AdapterLuid.HighPart << 32) |
			      (unsigned int)d.AdapterLuid.LowPart;
			ok = true;
		}
		ad->Release();
	}
	fac->Release();
	return ok;
#else
	(void)idx;
	(void)out;
	return false;
#endif
}

bool FaceDetector::init(const std::string &model_path_utf8,
			     std::string &error, int provider,
			     int cpu_threads)
{
	/* whole init (table swap, deinit, session + EP/engine build)
	   under one lock: a CUDA-EP teardown interleaving another
	   provider build corrupted the heap and crashed OBS */
	std::lock_guard<NamedMutex> ort_guard(g_ort_mtx);
	#ifdef FACEMOSAIC_HARNESS
	/* standalone harness: FM_PROVIDER=0|1|2, FM_RUNTIMES=<dir> */
	if (const char *pv = getenv("FM_PROVIDER"))
		provider = atoi(pv);
#endif

	if (provider < 0 || provider > 3)
		provider = 0;
	/* this plugin stays on its own ORT 1.24 binaries: CUDA/TensorRT-RTX
	   need the shared 1.32 host which only the yolo26 plugin may own
	   (single owner per process; see filter.cpp note) */
	if (provider > 1)
		provider = 1;
	if (model_path_utf8.empty()) {
		error = "empty model path";
		return false;
	}

	/* provider-specific ORT binary + matching Env (kept alive across
	   provider switches: sessions referencing an older Env are rebuilt
	   by the caller's model_dirty path) */
	/* runtime dir, hoisted: the provider append below
	   needs it too */
	std::wstring rdir;
	{
		/* 意図的リーク: atexit時のデストラクタ実行はORT静的破棄順問題(g_ortガベージ化)
		   で二次クラッシュする (2026-11-28 実測/DLL側dump: RIP=??__Fenvs) */
		static std::vector<std::unique_ptr<Ort::Env>> &envs =
			*new std::vector<std::unique_ptr<Ort::Env>>();
		static Ort::Env *g_env = nullptr;
		static int g_env_provider = -1;
	#ifdef FACEMOSAIC_HARNESS
		char *rp = nullptr;
		const char *rt = getenv("FM_RUNTIMES");
		if (rt && *rt) {
			int wn = MultiByteToWideChar(CP_UTF8, 0, rt, -1,
						     nullptr, 0);
			std::wstring w(wn > 0 ? wn : 1, 0);
			if (wn > 0)
				MultiByteToWideChar(CP_UTF8, 0, rt, -1, &w[0],
						    wn);
			rdir = w.c_str();
		}
#else
		rdir = plugin_dir();
		/* walk up from the plugin dir (max 4 levels) to find a
		   sibling _shared-runtimes (release layout ships
		   plugins\_shared-runtimes without per-plugin copies; the
		   old fixed one-level lookup failed on clean installs =
		   gle 126). Fall back to the legacy per-plugin runtimes
		   dir. Both plugins resolve to ONE shared
		   onnxruntime_cpu.dll instance (single-owner policy). */
		if (!rdir.empty()) {
			std::wstring shared;
			{
				namespace fs = std::filesystem;
				fs::path p = fs::path(rdir);
				for (int i = 0; i < 4 && !p.empty(); i++) {
					fs::path cand = p / L"_shared-runtimes";
					if (fs::exists(cand)) {
						shared = cand.wstring();
						break;
					}
					p = p.parent_path();
				}
			}
			if (!shared.empty() &&
			    std::filesystem::exists(
				    std::filesystem::path(shared) / L"cpu" /
				    L"onnxruntime_cpu.dll"))
				rdir = shared;
			else
				rdir += L"\\runtimes";
		}
#endif
		std::lock_guard<NamedMutex> lk(g_ort_mtx);
		const OrtApi *api = table_for(provider, rdir, error);
		if (!api)
			return false;
		/* CUDA EP loads cudnn/cublas via the ordinary search path at
		   session init: expose the runtime dir through PATH as well */
		if ((provider == 2 || provider == 3) &&
		    !rdir.empty()) {
			wchar_t buf[32768];
			if (GetEnvironmentVariableW(L"PATH", buf, 32767) > 0) {
				std::wstring pa = buf;
				std::wstring add = rdir +
					    (provider == 3 ? L"\\trtx"
							     : L"\\cuda");
				wchar_t full[4096];
				if (GetFullPathNameW(add.c_str(), 4096, full,
						     nullptr) > 0)
					add = full;
				if (pa.find(add) == std::wstring::npos) {
					pa += L";";
					pa += add;
					SetEnvironmentVariableW(L"PATH", pa.c_str());
				}
			}
		}
		/* free our old objects under the table that allocated them */
		if (own_provider_ >= 0 && g_table[own_provider_])
			Ort::InitApi(g_table[own_provider_]);
		deinit();
		if (g_provider_cur != provider) {
			g_provider_cur = provider;
			g_gen++;
		}
		Ort::InitApi(api);
		/* ONE Env per ORT binary: TRTX and CUDA run on the same
		   onnxruntime_cpu.dll instance and must share a single Env.
		   Two Envs inside one ORT binary is the classic heap-
		   corruption hazard and was the true source of the provider-
		   switch crashes (venv python never crashed: one env, many
		   sessions). */
		const int ekey = (provider == 2 || provider == 3) ? 2 : provider;
		if (g_env_provider != ekey || !g_env) {
#ifdef FACEMOSAIC_HARNESS
			const int sev = ORT_LOGGING_LEVEL_VERBOSE;
#else
			const int sev = ORT_LOGGING_LEVEL_ERROR;
#endif

			envs.push_back(std::make_unique<Ort::Env>(
				(OrtLoggingLevel)sev, "obs-face-mosaic"));
			g_env = envs.back().get();
			g_env_provider = ekey;
		}
		env_ = g_env;
		own_provider_ = provider;
		rt_gen_ = g_gen;
	}

	try {
		options = std::make_unique<fm_leaky_opts>();
		options->SetIntraOpNumThreads(cpu_threads < 1 ? 1 :
						     cpu_threads);
		options->SetInterOpNumThreads(1);
		options->SetGraphOptimizationLevel(
			GraphOptimizationLevel::ORT_ENABLE_ALL);
		bool appended = false;
		if (provider == 1 || provider == 2 ||
		    provider == 3) {
			try {
				if (provider == 2) {
					/* CUDA is not in the generic
					   string-append list: use the
					   dedicated struct API */
					OrtCUDAProviderOptions co{};
					co.device_id = 0;
					co.cudnn_conv_algo_search =
						static_cast<
							OrtCudnnConvAlgoSearch>(
							0); /* EXHAUSTIVE:
							       slower init,
							       faster steady
							       state */
					options->
						AppendExecutionProvider_CUDA(
							co);
				} else if (provider == 3) {
					/* serialize EP registration + device
					   attach: two filters initializing
					   concurrently otherwise race and one
					   silently drops to CPU */
					std::lock_guard<NamedMutex>
					    elk(g_ort_mtx);
					/* TensorRT-RTX plugin EP: register the library on
					   the host env, then attach via the device API */
					/* one registration per host env (re-registering the
					   same name on the same env fails and would push
					   this session to CPU) */
					static const void *ep_env = nullptr;
					if (ep_env != (const void *)env_) {
						try {
							env_->RegisterExecutionProviderLibrary(
							    "NvTensorRTRTXExecutionProvider",
							    rdir + L"\\trtx\\"
							    L"onnxruntime_providers_"
							    L"nv_tensorrt_rtx.dll");
						} catch (const Ort::Exception &re) {
							/* the sibling plugin registered this shared
							   host first: registration is process-global,
							   just reuse it */
							if (!std::strstr(re.what(), "already registered"))
								throw;
						}
						ep_env = (const void *)env_;
					}
					std::vector<Ort::ConstEpDevice> devs;
					for (auto &d : env_->GetEpDevices())
						if (d.EpName() ==
						    std::string_view("NvTensorRTRTX"
								     "ExecutionProvider"))
							devs.push_back(d);
					if (devs.empty())
						throw std::runtime_error(
						    "no TensorRT-RTX device");
					/* per-plugin engine cache: both plugins now
					   share one host and dir; concurrent builds in
					   one cache dir collided before */
					const std::wstring cache_dir =
						rdir + L"\\trt-cache-" L"" FACEMOSAIC_TAG;
					std::filesystem::create_directories(cache_dir);
					std::unordered_map<std::string, std::string>
						topts;
					/* CUDA graphs must stay OFF: the TRTX EP pins
					   input/output buffers at capture time, and with
					   OBS feeding fresh frames the graph replayed the
					   FIRST captured frame forever (mosaic frozen on the
					   initial face position, 2026-11-27 user report). */
					topts["enable_cuda_graph"] = "0";
					/* OBS is a D3D11 graphics process: the EP default
					   cudaMallocAsync allocator intermittently fails
					   there ('could not build execution context' when a
					   second engine builds while one is already running,
					   e.g. switching models live). The EP itself names
					   the synchronous allocator as the workaround for
					   CUDA-in-graphics interop environments. */
					topts["nv_use_sync_gpu_allocator"] = "1";
					topts["nv_runtime_cache_path"] =
						to_utf8(cache_dir);
					options->AppendExecutionProvider_V2(
						*env_, devs, topts);
				} else {
					/* Pin DirectML by DXGI adapter index: the DML EP's
					   device_id is the EnumAdapters index (same order as
					   our combo). Session-config keys are ignored by the
					   DML factory; the official entry point is the
					   OrtDmlApi SessionOptionsAppendExecutionProvider_DML. */
					bool pinned = false;
					if (gpu_sel_ > 0) {
										struct fm_ort_dml_api {
															OrtStatus *(*append)(OrtSessionOptions *,
																																								  int32_t);
										};
										const void *papi = nullptr;
										OrtStatus *st = Ort::GetApi()
																									.GetExecutionProviderApi("DML", 1,
																																								   &papi);
										if (st)
															Ort::GetApi().ReleaseStatus(st);
										if (!st && papi) {
															auto *dml = static_cast<const fm_ort_dml_api *>(
																									papi);
															st = dml->append(static_cast<fm_leaky_opts &>(*options).raw(),
																														 gpu_sel_ - 1);
															if (st) {
																				fm_log("DirectML adapter #%d unavailable (%s): using default",
																									 gpu_sel_, Ort::GetApi().GetErrorMessage(st));
																				Ort::GetApi().ReleaseStatus(st);
															} else {
																				pinned = true;
																				fm_log("DirectML pinned to adapter #%d (DXGI index)",
																									 gpu_sel_);
															}
										}
					}
					if (!pinned)
										options->AppendExecutionProvider(
															"DmlExecutionProvider", {});

				}
				appended = true;
			} catch (const std::exception &e) {
				fm_log("%s unavailable (%s), using CPU",
				       provider == 2    ? "CUDA"
							 : provider == 3 ? "TensorRT-RTX"
								 : "DirectML",
				       e.what());
	#ifdef FACEMOSAIC_HARNESS
				printf("EP append failed: %s\n", e.what());
#endif

			}
		}

	#ifdef _WIN32
		int len = MultiByteToWideChar(CP_UTF8, 0,
					      model_path_utf8.c_str(), -1,
					      nullptr, 0);
		std::wstring wpath(len, 0);
		MultiByteToWideChar(CP_UTF8, 0, model_path_utf8.c_str(), -1,
				    wpath.data(), len);
		session = std::make_unique<Ort::Session>(*env_, wpath.c_str(),
							  *options);
#else
		session = std::make_unique<Ort::Session>(
			*env_, model_path_utf8.c_str(),
									      *options);
#endif


		Ort::AllocatorWithDefaultOptions alloc;

		/* input */
		auto in_meta = session->GetInputNameAllocated(0, alloc);
		in_name_ = in_meta.get();
		Ort::TypeInfo it = session->GetInputTypeInfo(0);
		auto itis = it.GetTensorTypeAndShapeInfo();
		auto dims = itis.GetShape();
		/* dims: 1 x 3 x H x W (may be dynamic <= 0) */
		if (dims.size() == 4) {
			in_h_ = dims[2] > 0 ? (int)dims[2] : 320;
			in_w_ = dims[3] > 0 ? (int)dims[3] : 320;
		}

		/* outputs: yunet exposes cls_* obj_* bbox_* ; yolo one tensor */
		size_t n_out = session->GetOutputCount();
		bool is_yunet = false;
		for (size_t i = 0; i < n_out; i++) {
			auto nm = session->GetOutputNameAllocated(i, alloc);
			std::string s = nm.get();
			if (s.rfind("cls_", 0) == 0)
				is_yunet = true;
		}

		if (is_yunet) {
			kind_ = model_kind::yunet;
			/* request in this exact order */
			out_names_ = {"cls_8",  "cls_16", "cls_32",
				      "obj_8",  "obj_16", "obj_32",
				      "bbox_8", "bbox_16", "bbox_32"};
		} else {
			kind_ = model_kind::yolo_face;
			/* request only the first output to stay light */
			auto nm = session->GetOutputNameAllocated(0, alloc);
			out_names_.push_back(nm.get());
		}

		in_ptrs_.clear();
		out_ptrs_.clear();
		in_ptrs_.push_back(in_name_.c_str());
		for (auto &o : out_names_)
			out_ptrs_.push_back(o.c_str());

		in_shape_ = {1, 3, (int64_t)in_h_, (int64_t)in_w_};

		fm_log("model loaded: %s (kind=%s, input %dx%d)",
		       model_path_utf8.c_str(),
		       kind_ == model_kind::yunet ? "yunet" : "yolo-face",
		       in_w_, in_h_);
		cuda_active_ = (provider == 2 || provider == 3) &&
			     appended;
		dml_active_ = provider == 1 && appended;
		fm_log("inference backend: %s",
		       provider == 3 && appended
				   ? "TensorRT-RTX"
				   : cuda_active_ ? "CUDA"
						  : dml_active_ ? "DirectML"
								: "CPU");
		return true;
	} catch (const Ort::Exception &e) {
		error = e.what();
		deinit();
		return false;
	}
}

void FaceDetector::deinit()
{
	if (own_provider_ >= 0 && g_table[own_provider_]) {
		std::lock_guard<NamedMutex> lk(g_ort_mtx);
		Ort::InitApi(g_table[own_provider_]);
		session.reset();
		options.reset();
		in_ptrs_.clear();
		out_ptrs_.clear();
		out_names_.clear();
		input_buf_.clear();
		own_provider_ = -1;
		return;
	}
	session.reset();
	options.reset();
	in_ptrs_.clear();
	out_ptrs_.clear();
	out_names_.clear();
	input_buf_.clear();
}

/* ------------------------------------------------------------------ */
/* NMS                                                                 */
/* ------------------------------------------------------------------ */

static float iou(const face_box &a, const face_box &b)
{
	float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
	float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
	float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
	float ua = (a.x2 - a.x1) * (a.y2 - a.y1) +
		   (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
	return ua > 0.f ? inter / ua : 0.f;
}

static std::vector<face_box> nms(std::vector<face_box> boxes, float thr,
				 size_t max_keep)
{
	std::sort(boxes.begin(), boxes.end(),
		  [](const face_box &a, const face_box &b) {
			  return a.conf > b.conf;
		  });
	std::vector<face_box> keep;
	std::vector<bool> sup(boxes.size(), false);
	for (size_t i = 0; i < boxes.size(); i++) {
		if (sup[i])
			continue;
		keep.push_back(boxes[i]);
		if (keep.size() >= max_keep)
			break;
		for (size_t j = i + 1; j < boxes.size(); j++)
			if (!sup[j] && iou(boxes[i], boxes[j]) > thr)
				sup[j] = true;
	}
	return keep;
}

/* ------------------------------------------------------------------ */
/* detect                                                              */
/* ------------------------------------------------------------------ */

static inline void clamp_box(face_box &b)
{
	b.x1 = std::max(0.f, std::min(1.f, b.x1));
	b.y1 = std::max(0.f, std::min(1.f, b.y1));
	b.x2 = std::max(0.f, std::min(1.f, b.x2));
	b.y2 = std::max(0.f, std::min(1.f, b.y2));
}

std::vector<face_box> FaceDetector::detect(const uint8_t *bgra,
					   uint32_t linesize,
					   const scan_geom &g,
					   float conf_thr)
{
	std::lock_guard<NamedMutex> lk(g_ort_mtx);
	if (own_provider_ >= 0 && g_table[own_provider_])
		Ort::InitApi(g_table[own_provider_]);
	if (!session)
		return {};

	const int W = in_w_, H = in_h_;
	const size_t plane = (size_t)W * H;

	/* BGRA -> float NCHW */
	input_buf_.resize(plane * 3);
	float *B = input_buf_.data();
	float *G = B + plane;
	float *Rr = G + plane;
	const float sc = kind_ == model_kind::yunet ? 1.0f : 1.0f / 255.0f;

	for (int y = 0; y < H; y++) {
		const uint8_t *row = bgra + (size_t)y * linesize;
		for (int x = 0; x < W; x++) {
			const uint8_t *px = row + (size_t)x * 4;
			size_t i = (size_t)y * W + x;
			B[i] = px[0] * sc;
			G[i] = px[1] * sc;
			Rr[i] = px[2] * sc;
		}
	}

	try {
		Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
			OrtArenaAllocator, OrtMemTypeDefault);
		Ort::Value input = Ort::Value::CreateTensor<float>(
			mem, input_buf_.data(), input_buf_.size(),
			in_shape_.data(), in_shape_.size());

		auto outs = session->Run(Ort::RunOptions{nullptr},
					 in_ptrs_.data(), &input, 1,
					 out_ptrs_.data(), out_ptrs_.size());

		/* rt px -> normalized source coords */
		auto norm = [&](float px, float py, float &nx, float &ny) {
			nx = (px - g.pad_x) / g.scale / (float)g.src_w;
			ny = (py - g.pad_y) / g.scale / (float)g.src_h;
		};

		std::vector<face_box> boxes;

		if (kind_ == model_kind::yunet) {
			/* outs order: cls_8/16/32, obj_8/16/32, bbox_8/16/32 */
			const int strides[3] = {8, 16, 32};
			for (int s = 0; s < 3; s++) {
				int st = strides[s];
				int rows = H / st, cols = W / st;
				const float *cls = outs[s].GetTensorData<float>();
				const float *obj = outs[3 + s].GetTensorData<float>();
				const float *bb = outs[6 + s].GetTensorData<float>();

				for (int r = 0; r < rows; r++) {
					for (int c = 0; c < cols; c++) {
						size_t idx = (size_t)r * cols + c;
						float cs = std::min(1.f, std::max(0.f, cls[idx]));
						float os = std::min(1.f, std::max(0.f, obj[idx]));
						float score = sqrtf(cs * os);
						if (score < conf_thr)
							continue;
						float cx = ((float)c + bb[idx * 4 + 0]) * st;
						float cy = ((float)r + bb[idx * 4 + 1]) * st;
						float w = expf(bb[idx * 4 + 2]) * st;
						float h = expf(bb[idx * 4 + 3]) * st;

						face_box b;
						norm(cx - w / 2.f, cy - h / 2.f, b.x1, b.y1);
						norm(cx + w / 2.f, cy + h / 2.f, b.x2, b.y2);
						b.conf = score;
						clamp_box(b);
						if (b.x2 - b.x1 > 0.002f && b.y2 - b.y1 > 0.002f)
							boxes.push_back(b);
					}
				}
			}
			return nms(std::move(boxes), 0.3f, 128);
		} else {
			/* yolo-face: [1,5,N] or [1,N,5] (cx,cy,w,h,conf in rt px) */
			const float *o = outs[0].GetTensorData<float>();
			auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
			if (shp.size() != 3)
				return {};
			int a = (int)shp[1], bdim = (int)shp[2];
			int n, feat;
			bool row_major; /* feature index first dim */
			if (a <= 10) { /* [1,5,N] */
				feat = a;
				n = bdim;
				row_major = true;
			} else { /* [1,N,5] */
				n = a;
				feat = bdim;
				row_major = false;
			}
			if (feat < 5)
				return {};

			for (int i = 0; i < n; i++) {
				auto at = [&](int f) {
					return row_major ? o[(size_t)f * n + i]
							 : o[(size_t)i * feat + f];
				};
				float conf = at(4);
				if (conf < conf_thr)
					continue;
				float cx = at(0), cy = at(1);
				float w = at(2), h = at(3);

				face_box b;
				norm(cx - w / 2.f, cy - h / 2.f, b.x1, b.y1);
				norm(cx + w / 2.f, cy + h / 2.f, b.x2, b.y2);
				b.conf = conf;
				clamp_box(b);
				if (b.x2 - b.x1 > 0.002f && b.y2 - b.y1 > 0.002f)
					boxes.push_back(b);
			}
			return nms(std::move(boxes), 0.45f, 128);
		}
	} catch (const Ort::Exception &e) {
		fm_log("inference error: %s", e.what());
		return {};
	}
}
