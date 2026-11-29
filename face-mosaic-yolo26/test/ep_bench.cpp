/* raw CUDA-EP benchmark via pure C API (no Ort:: wrapper) */
#include <onnxruntime_c_api.h>
#include <windows.h>
#include <cstdio>
#include <vector>
#include <chrono>
#include <string>

int main(int argc, char **argv)
{
	/* argv: <model.onnx> <unused> <cuda_graph 0/1> [iters] */
	const wchar_t *dll = L"C:\\Users\\Marimo\\Desktop\\mimocode\\OBSPLUG"
			     L"IN_34\\obs-face-mosaic-yolo26\\third_party"
			     L"\\runtimes\\cuda\\onnxruntime.dll";
	HMODULE h = LoadLibraryExW(dll, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	if (!h) {
		printf("dll load fail %lu\n", GetLastError());
		return 1;
	}
	typedef const OrtApiBase *(*GetApiBaseFn)(void);
	auto bfn = (GetApiBaseFn)GetProcAddress(h, "OrtGetApiBase");
	const OrtApi *api = bfn()->GetApi(18);

	OrtEnv *env = nullptr;
	if (api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "bench", &env))
		return 2;
	OrtSessionOptions *so = nullptr;
	api->CreateSessionOptions(&so);

	bool use_graph = argc > 3 && atoi(argv[3]);
	OrtCUDAProviderOptionsV2 *opts = nullptr;
	if (api->CreateCUDAProviderOptions(&opts))
		return 3;
	const char *keys[] = { "device_id", "cudnn_conv_algo_search",
			       "cudnn_conv_use_max_workspace",
			       "enable_cuda_graph" };
	/* V2 API takes enum *names*, not digits */
	const char *vals[] = { "0", "HEURISTIC", "1", "0" };
	int nk = 3;
	if (use_graph) {
		vals[3] = "1";
		nk = 4;
	}
	OrtStatus *st =
		api->UpdateCUDAProviderOptions(opts, keys, vals, (size_t)nk);
	if (st) {
		printf("update fail: %s\n", api->GetErrorMessage(st));
		return 4;
	}
	st = api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, opts);
	if (st) {
		printf("append fail: %s\n", api->GetErrorMessage(st));
		return 5;
	}

	OrtSession *sess = nullptr;
	std::wstring mp;
	for (const char *c = argv[1]; *c; c++)
		mp += (wchar_t)(unsigned char)*c;
	st = api->CreateSession(env, mp.c_str(), so, &sess);
	if (st) {
		printf("session fail: %s\n", api->GetErrorMessage(st));
		return 6;
	}

	std::vector<int64_t> shape{ 1, 3, 640, 640 };
	std::vector<float> data(3 * 640 * 640, 0.5f);
	OrtMemoryInfo *mi = nullptr;
	api->CreateMemoryInfo("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault,
			      &mi);
	const char *in_name = "images";
	OrtValue *in = nullptr;
	if (api->CreateTensorWithDataAsOrtValue(
		    mi, data.data(), data.size() * 4, shape.data(), 4,
		    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in))
		return 7;

	const char *real_out = "output0";
	{
		OrtAllocator *ra = nullptr;
		api->GetAllocatorWithDefaultOptions(&ra);
		char *nm = nullptr;
		if (!api->SessionGetOutputName(sess, 0, ra, &nm))
			real_out = nm;
	}

	auto t0 = std::chrono::steady_clock::now();
	int n = argc > 4 ? atoi(argv[4]) : 100;
	int errs = 0;
	for (int i = 0; i < n; i++) {
		OrtValue *out = nullptr;
		OrtStatus *rs = api->Run(sess, nullptr, &in_name,
					(const OrtValue *const *) &in, 1,
					&real_out, 1, &out);
		if (rs) {
			if (errs++ == 0)
				printf("run fail: %s\n",
				       api->GetErrorMessage(rs));
			api->ReleaseStatus(rs);
			continue;
		}
		if (out)
			api->ReleaseValue(out);
	}
	auto t1 = std::chrono::steady_clock::now();
	printf("avg %.2f ms over %d (%s, errs %d)\n",
	       std::chrono::duration<double, std::milli>(t1 - t0).count() / n,
	       n, use_graph ? "cuda-graph" : "plain", errs);
	return 0;
}
