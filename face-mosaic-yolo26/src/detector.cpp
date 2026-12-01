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
	/* 2026-11-29 根本修正 (2段):
	   1) Win32 mutexは非再帰なのに init() が同一スレッドで二重 lock
	      する経路があった (関数先頭 + Envブロック)。h が効いていれば
	      デッドロックするはずなのに一切起きなかった = h がNULL
	      (CreateMutex失敗) で **ロックが一度も機能していなかった**。
	      それで Ort::InitApi (api_スワップ) が並行実行され、
	      `call [api_+0x18]` ガベージ参照クラッシュ (init+0x734、
	      2フィルタ併存でのみ再現) を起こしていた。
	   2) 本則はプロセス内 recursive_mutex に移行 (必ず効く・再帰可)。
	      名前付きカーネル mutex は取れた時のみ追加の直交化に使う。 */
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
	/* 2026-11-29 事件の真犯人: TRTX は provider==3 だがこの配列は
	   3要素だった。g_table[3] は OOB (隣接静的データと重なり)、
	   書き込みは隣変数を破壊し、読み出し (208の早期return) は
	   0x80000002 等のガベージを api テーブルとして返した
	   → call [api+0x18] で AV。3日間追ったクラッシュ/
	   fused-node失敗の全症状がこれで説明つく
	   (無切替起動だった検証環境だけたまたま無傷)。 */
static const OrtApi *g_table[4] = {nullptr, nullptr, nullptr, nullptr};
static_assert(sizeof(g_table) / sizeof(g_table[0]) >= 4,
	      "provider index 0=cpu 1=dml 2=cuda 3=trtx must fit");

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

/* FACEMOSAIC_VERBOSE マーカーで有効化する ORT verbose ログフラグ */
static std::wstring plugin_dir();
static bool g_fm_verbose = false;

/* TRTX系DLLを起動時(module_load=メインスレッド)に先読みする。
   ワーカーからの初回LoadLibraryはローダロック×USER32(DllMain attach が
   user32を叩く)デッドロックに当たることがあり、OBS重環境で
   「TRTX選択でハング/クラッシュ」の真犯人だった(2026-11-28 live dump:
   ワーカー=LdrpLoaderLock待ち、新スレッド=ローダロック保持でwin32u待ち)。
    attachを単発・単一スレッドで済ませると回避できる。 */
/* walk up (max 4 levels) from the plugin dir looking for a sibling
   _shared-runtimes (the RELEASE layout ships it next to the plugins in
   plugins\_shared-runtimes, no per-plugin runtimes copies). The old
   fixed "one level above the plugin" lookup only matched development
   layouts and silently failed on clean release installs (gle 126). */
std::wstring fm_shared_runtimes(const std::wstring &plugindir)
{
	namespace fs = std::filesystem;
	fs::path p = fs::path(plugindir);
	for (int i = 0; i < 4 && !p.empty(); i++) {
		fs::path cand = p / L"_shared-runtimes";
		if (fs::exists(cand))
			return cand.wstring();
		p = p.parent_path();
	}
	return std::wstring();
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
void fm_prelaunch_trtx_dlls()
{
	std::wstring rdir = plugin_dir();
	if (rdir.empty())
		return;
	namespace fs = std::filesystem;
	fs::path shared = fs::path(fm_shared_runtimes(rdir));
	fs::path base = (!shared.empty() && fs::exists(shared / L"trtx")) ?
		shared :
		fs::path(rdir) / L"runtimes";
	fs::path tdir = base / L"trtx";
	if (!fs::exists(tdir))
		return;
	static const wchar_t *names[] = {
		L"cudart64_13.dll",
		L"tensorrt_rtx_1_7.dll",
		L"tensorrt_onnxparser_rtx_1_7.dll",
		L"tensorrt_plugins.dll",
		L"onnxruntime_providers_nv_tensorrt_rtx.dll",
	};
	int ok = 0;
	for (auto n : names) {
		fs::path p = tdir / n;
		if (!fs::exists(p))
			continue;
		/* keep the handle forever (never FreeLibrary) */
		if (LoadLibraryExW(p.c_str(), nullptr,
				   LOAD_WITH_ALTERED_SEARCH_PATH))
			ok++;
		else
			fm_log("TRTX preload failed: %ls gle=%lu", n,
			       GetLastError());
	}
	/* ORT host dlls (cpu=1.32/TRTX host, dml) も worker 側の
	   LoadLibrary に任せてると attach ラッチに当たる */
	{
		fs::path b2 = fs::exists(base / L"cpu") ? base : shared;
		const wchar_t *hosts[] = {
			L"cpu\\onnxruntime_cpu.dll",
			L"dml\\onnxruntime_dml.dll",
		};
		for (auto h : hosts) {
			fs::path p = b2 / h;
			if (fs::exists(p))
				LoadLibraryExW(p.c_str(), nullptr,
						 LOAD_WITH_ALTERED_SEARCH_PATH);
		}
	}
	/* CUDAドライバを今のうちに起動的初期化する:
	   TRTXビルド中に libcuda が新規スレッドを生成すると、その
	   DLL_THREAD_ATTACH がローダロック×USER32(win32k)で詰まり
	   OBSごとデッドロックする (2026-11-28 live dump 解析)。
	   起動直後の単一スレッド時間帯で済ませておく。 */
	{
		HMODULE cu = LoadLibraryExW(L"libcuda.dll", nullptr, 0);
		if (!cu)
			cu = LoadLibraryExW(L"nvcuda.dll", nullptr, 0);
		if (cu) {
			using InitFn = int (*)(void);
			InitFn init = (InitFn)GetProcAddress(cu, "cuInit");
			if (init)
				fm_log("cuInit prewarm rc=%d", init());
		}
	}
	fm_log("TRTX dll chain preloaded (%d/%d)", ok,
	       (int)(sizeof(names) / sizeof(names[0])));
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
	/* 2026-11-28 深夜: ユーザー/自環境で api テーブルが
	   0x80000002 等のガベージになる事例 (init+0x734 の
	   call [api_+0x18] が read=0/0x800002E2 でAV、obs3303
	   フルコレクションで3/3再現)。取得元で必ず検証し、
	   クラッシュではなく DML フォールバックへ落とす。
	   実測値はログに残して正体特定に使う。 */
	{
		MEMORY_BASIC_INFORMATION mbi;
		if (VirtualQuery(api, &mbi, sizeof(mbi)) != sizeof(mbi) ||
		    mbi.State != MEM_COMMIT ||
		    !(mbi.Protect & (PAGE_READONLY | PAGE_READWRITE |
				     PAGE_EXECUTE_READ |
				     PAGE_EXECUTE_READWRITE))) {
			fm_log("table_for: REJECTED garbage api=%p (prov=%d)",
			       api, provider);
			error = "invalid ORT api table (rejected)";
			return nullptr;
		}
		/* テーブル先端スロットも読めることを確認する
		   ([api+0x18] 呼び出しが落ちた実例があるため) */
		if (IsBadReadPtr((const char *)api + 0x18, 8)) {
			fm_log("table_for: REJECTED unreadable api+0x18 api=%p",
			       api);
			error = "unreadable ORT api table (rejected)";
			return nullptr;
		}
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
	/* CUDA EP hits 'DefaultLogger but none has been registered'
	   asserts on the shared 1.32 host (user OBS 07:20 log) and is
	   slower than DML anyway (22.7 vs 13.9ms measured): fold it
	   into DirectML. */
	if (provider == 2)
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
		/* 意図的リーク: envs は delete させない。
		   unique_ptr<Ort::Env> の静的vectorだと atexit/DLL解放時に
		   デストラクタが走るが、その頃 Ort::Global は先に片付いて
		   g_ort=0x80000002 ガベージ → ReleaseEnv 呼び出しで二次クラッ
		   シュ (2026-11-28 user dump: RIP=??__Fenvs, call [rax+0x2e0])。
		   ポインタ確保+非解放なら atexit 登録自体が発生しない。 */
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
		/* prefer a _shared-runtimes found by walking up from the
		   plugin dir (release layout); fall back to the legacy
		   per-plugin runtimes dir. Both plugins must resolve to
		   ONE shared onnxruntime_cpu.dll instance (single-owner
		   policy, see crash saga notes). */
		if (!rdir.empty()) {
			std::wstring shared = fm_shared_runtimes(rdir);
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
			/* 2026-11-29 深夜 総決算パッチ:
			   Env生成をC-API明示呼び出しへ変更。C++ラッパの
			   Ort::Env は GetApi() (モジュール共通のガード付き
			   静的) を経由するが、ユーザー環境でその静的が
			   provider切替時に NULL/0x80000002 系ガベージを
			   返し `call [api+0x18]` でAV (init+0x7b4,
			   obs64.exe 04:37 dump) していた。
			   ここでは (a) 生成前にスロット自体を read 検証、
			   (b) ダンプで判明した 0x18=CreateEnv スロットを
			   実名でログ、(c) 失敗時は例外でなく DML へ
			   フォールバック、の三点でクラッシュ経路を封じる。
			   ※ reinterpret_castadopt は使わない (21:50 の
			   先頭8バイト誤読クラッシュの実例あり)。
			   Ort::Env(OrtEnv*) の正当な ctor で adopt する。 */
			void *slotv = nullptr;
			if (IsBadReadPtr((const void *)&(*api).CreateEnv, 8)) {
				error = "CreateEnv slot unreadable in api table";
				fm_log("env: REJECTED unreadable CreateEnv slot api=%p",
				       (const void *)api);
				return false;
			}
			slotv = *(void **)&(*api).CreateEnv;
			if (IsBadReadPtr(slotv, 16)) {
				error = "CreateEnv function body unreadable";
				fm_log("env: REJECTED CreateEnv fn=%p api=%p",
				       slotv, (const void *)api);
				return false;
			}
			HMODULE slot_mod = nullptr;
			GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
					GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				(LPCWSTR)slotv, &slot_mod);
			fm_log("env: api=%p CreateEnv=%p owner=%s prov=%d",
			       (const void *)api, slotv,
			       slot_mod ? "ok" : "?", provider);
			OrtEnv *raw = nullptr;
			OrtStatus *st = (*api).CreateEnv(
				ORT_LOGGING_LEVEL_WARNING, "obs-face-mosaic",
				&raw);
			if (st) {
				error = "CreateEnv failed";
				(*api).ReleaseStatus(st);
				return false;
			}
			/* Env は意図的に生涯リーク (既存設計同様、
			   解放はしない) */
			g_env = new Ort::Env(raw); /* adopt, never freed */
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
					for (size_t di = 0; di < devs.size(); di++)
						fm_log("TRTX device #%zu: vendor=0x%x"
						       " id=0x%x (%s)",
						       di + 1,
						       devs[di].Device().VendorId(),
						       devs[di].Device().DeviceId(),
						       devs[di].Device().Vendor());
					bool trtx_pinned = false;
					if (gpu_sel_ > 0) {
						if (devs.size() > 1 &&
						    (size_t)gpu_sel_ <= devs.size()) {
							trtx_pinned = true;
							/* NOTE: indexes the TRTX-capable
							   device list, logged above as
							   TRTX device #N */
							std::vector<Ort::ConstEpDevice> one;
							one.push_back(devs[gpu_sel_ - 1]);
							devs = one;
						} else if (devs.size() == 1) {
							fm_log("gpu selection ignored:"
							       " only one TensorRT-RTX"
							       " capable device");
						}
					}
					if (getenv("FACEMOSAIC_FORCE_FAIL"))
						throw std::runtime_error(
						    "forced fail (fallback test)");
					/* per-plugin engine cache: both plugins now
					   share one host and dir; concurrent builds in
					   one cache dir collided before */
					const std::wstring cache_dir =
						rdir + L"\\rt-cache-" L"" FACEMOSAIC_TAG
							L"-g0" +
						(trtx_pinned
							 ? L"-gpu" + std::to_wstring(gpu_sel_)
							 : L""); /* per-GPU namespace: engines
							    are device-specific binaries */
					std::filesystem::create_directories(cache_dir);
					std::unordered_map<std::string, std::string>
						topts;
					/* CUDA graphs must stay OFF: the TRTX EP pins
					   input/output buffers at capture time, and with
					   OBS feeding fresh frames the graph replayed the
					   FIRST captured frame forever (mosaic frozen on the
					   initial face position, 2026-11-27 user report). */
					topts["enable_cuda_graph"] = "0";
					/* 2026-11-28 実測バanned(両方):
					   nv_use_sync_gpu_allocator=1 → 選択瞬間クラッシュ、
					   nv_detailed_build_log=1 → DefaultLogger未登録で
					   abort(dump無しexit1、私環境で再現)。既定オプション
					   のみで運用する。 */
					topts["nv_runtime_cache_path"] =
						to_utf8(cache_dir);
					options->AppendExecutionProvider_V2(
						*env_, devs, topts);
				} else if (provider == 1) {
					/* pin DirectML to a specific
					   adapter: device_id = DXGI LUID
					   packed (low | high<<32), decimal */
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
			/* single-output models: yolo26 end-to-end
			   [1,300,6] (x1,y1,x2,y2,score,cls, NMS baked in)
			   or legacy yolo-face [1,5,N] / [1,N,5] */
			auto otm = session->GetOutputTypeInfo(0);
			auto oshape = otm.GetTensorTypeAndShapeInfo().GetShape();
			if (oshape.size() == 3 && oshape[2] == 6) {
				kind_ = model_kind::yolo26;
			} else if (oshape.size() == 3 && oshape[1] == 15) {
				/* raw ultralytics head [1, 4+ncols, 8400], no NMS:
				   cols = face + 3 extra head classes; score=raw sig */
				kind_ = model_kind::yolo26_raw;
			} else {
				kind_ = model_kind::yolo_face;
			}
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
		       kind_ == model_kind::yunet      ? "yunet"
		       : kind_ == model_kind::yolo26    ? "yolo26"
		       : kind_ == model_kind::yolo26_raw ? "yolo26-raw"
		       : "yolo-face",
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
		} else if (kind_ == model_kind::yolo26) {
			/* [1,300,6]: x1 y1 x2 y2 score cls, input-space px,
			   NMS already done inside the graph */
			const float *o = outs[0].GetTensorData<float>();
			auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
			if (shp.size() != 3 || shp[2] < 6)
				return {};
			int n = (int)shp[1];
			std::vector<face_box> boxes;
			for (int i = 0; i < n; i++) {
				const float *r = o + (size_t)i * 6;
				float score = r[4];
				if (score < conf_thr || (int)r[5] != 0)
					continue;
				face_box b;
				norm(r[0], r[1], b.x1, b.y1);
				norm(r[2], r[3], b.x2, b.y2);
				b.conf = score;
				clamp_box(b);
				if (b.x2 - b.x1 > 0.002f && b.y2 - b.y1 > 0.002f)
					boxes.push_back(b);
			}
			/* already disjoint; keep best 128 by score */
			std::sort(boxes.begin(), boxes.end(),
				  [](const face_box &a, const face_box &b) {
					  return a.conf > b.conf;
				  });
			if (boxes.size() > 128)
				boxes.resize(128);
			return boxes;
		} else if (kind_ == model_kind::yolo26_raw) {
			/* raw ultralytics head [1,15,8400], no NMS:
			   rows0-3 dx dy dw dh (input-space px), row4 face
			   score (sigmoid already applied in the head) */
			const float *o = outs[0].GetTensorData<float>();
			auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
			if (shp.size() != 3 || shp[1] < 5)
				return {};
			int n = (int)shp[2];
			const int W = in_w_, H = in_h_;
			(void)W;
			(void)H;
			(void)in_h_;
			std::vector<face_box> boxes;
			for (int i = 0; i < n; i++) {
				float score = o[(size_t)4 * n + i];
				if (score < conf_thr)
					continue;
				/* rows 0-3 are cx cy w h in input-space px */
				float cx = o[(size_t)0 * n + i];
				float cy = o[(size_t)1 * n + i];
				float bw = o[(size_t)2 * n + i];
				float bh = o[(size_t)3 * n + i];
				if (bw <= 0.f || bh <= 0.f)
					continue;
				face_box b;
				norm(cx - bw / 2.f, cy - bh / 2.f, b.x1, b.y1);
				norm(cx + bw / 2.f, cy + bh / 2.f, b.x2, b.y2);
				b.conf = score;
				clamp_box(b);
				if (b.x2 - b.x1 > 0.002f && b.y2 - b.y1 > 0.002f)
					boxes.push_back(b);
			}
			return nms(std::move(boxes), 0.4f, 128);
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
