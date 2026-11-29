/* minimal CUDA-EP stability probe: create session N times, run M times */
#include "../src/detector.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv)
{
	_putenv_s("FM_PROVIDER", "2");
	if (argc > 1)
		_putenv_s("FM_RUNTIMES", argv[1]);
	const char *model = argc > 2 ? argv[2]
		: "C:\Users\Marimo\Desktop\mimocode\OBSPLUGIN_34\obs-facemosaic-yolo26\data\models\yolo26x-face.onnx";
	for (int trial = 0; trial < 3; trial++) {
		FaceDetector det;
		std::string err;
		if (!det.init(model, err)) {
			printf("trial %d init FAIL: %s\n", trial, err.c_str());
			continue;
		}
		std::vector<uint8_t> dummy;
		int nulls = 0;
		/* detect() needs bgra buffer; use small 64x64 letterbox */
		scan_geom g{};
		g.rt_w = 640;
		g.rt_h = 640;
		g.scale = 1.0f;
		g.pad_x = 0;
		g.pad_y = 0;
		g.src_w = 640;
		g.src_h = 640;
		dummy.assign((size_t)g.rt_w * g.rt_h * 4, 128);
		int fails = 0;
		double total = 0;
		for (int i = 0; i < 40; i++) {
			auto t0 = std::chrono::steady_clock::now();
			auto boxes = det.detect(dummy.data(), g.rt_w * 4, g, 0.4f);
			if (boxes.empty())
				nulls++;
			auto t1 = std::chrono::steady_clock::now();
			total += std::chrono::duration<double, std::milli>(t1 - t0).count();
			(void)boxes;
		}
		printf("trial %d avg %.2f ms nulls %d/40\n", trial, total / 40,
			       nulls);
	}
	printf("probe done\n");
	return 0;
}
