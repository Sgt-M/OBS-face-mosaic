/* Standalone detector harness: correctness + speed bench.
 * Usage: detector_test <model.onnx> <image.jpg|png> [iters]
 */
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define FACEMOSAIC_HARNESS 1
#include "../src/detector.hpp"

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
	if (argc < 3) {
		printf("usage: %s <model.onnx> <image> [iters]\n", argv[0]);
		return 1;
	}
	int iters = argc > 3 ? atoi(argv[3]) : 100;

	FaceDetector det;
	std::string err;
	if (!det.init(argv[1], err)) {
		printf("init failed: %s\n", err.c_str());
		return 2;
	}

	int iw, ih, ch;
	uint8_t *rgb = stbi_load(argv[2], &iw, &ih, &ch, 3);
	if (!rgb) {
		printf("image load failed\n");
		return 3;
	}
	printf("image %dx%d, input %dx%d kind=%s\n", iw, ih, det.input_w(),
	       det.input_h(), det.kind() == model_kind::yunet ? "yunet"
							      : "yolo-face");

	/* build letterboxed BGRA */
	scan_geom g{};
	g.rt_w = det.input_w();
	g.rt_h = det.input_h();
	g.src_w = iw;
	g.src_h = ih;
	g.scale = std::min((float)g.rt_w / iw, (float)g.rt_h / ih);
	int nw = (int)(iw * g.scale), nh = (int)(ih * g.scale);
	g.pad_x = (g.rt_w - nw) / 2.f;
	g.pad_y = (g.rt_h - nh) / 2.f;

	std::vector<uint8_t> bgra((size_t)g.rt_w * g.rt_h * 4, 114);
	for (int y = 0; y < g.rt_h; y++) {
		for (int x = 0; x < g.rt_w; x++) {
			int sx = x - (int)g.pad_x, sy = y - (int)g.pad_y;
			uint8_t *d = &bgra[((size_t)y * g.rt_w + x) * 4];
			if (sx < 0 || sy < 0 || sx >= nw || sy >= nh) {
				d[0] = d[1] = d[2] = 114;
				d[3] = 255;
				continue;
			}
			int px = std::min(iw - 1, (int)((float)sx / g.scale));
			int py = std::min(ih - 1, (int)((float)sy / g.scale));
			const uint8_t *s = rgb + ((size_t)py * iw + px) * 3;
			d[0] = s[2]; /* B */
			d[1] = s[1];
			d[2] = s[0]; /* R */
			d[3] = 255;
		}
	}

	if (const char *dump = getenv("DUMP_PPM")) {
		FILE *f = fopen(dump, "wb");
		fprintf(f, "P6%c%d %d%c255%c", 10, g.rt_w, g.rt_h, 10, 10);
		for (int y = 0; y < g.rt_h; y++)
			for (int x = 0; x < g.rt_w; x++) {
				uint8_t *d = &bgra[((size_t)y * g.rt_w + x) * 4];
				fputc(d[2], f); fputc(d[1], f); fputc(d[0], f);
			}
		fclose(f);
	}
	auto t0 = std::chrono::high_resolution_clock::now();
	std::vector<face_box> boxes;
	for (int i = 0; i < iters; i++)
		boxes = det.detect(bgra.data(), g.rt_w * 4, g, argc > 4 ? atof(argv[4]) : 0.4f);
	auto t1 = std::chrono::high_resolution_clock::now();
	double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() /
		    iters;

	printf("avg inference: %.2f ms over %d iters\n", ms, iters);
	printf("detections: %zu\n", boxes.size());
	for (auto &b : boxes)
		printf("  box=(%.0f,%.0f)-(%.0f,%.0f) conf=%.2f\n", b.x1 * iw,
		       b.y1 * ih, b.x2 * iw, b.y2 * ih, b.conf);

	stbi_image_free(rgb);
	return 0;
}
