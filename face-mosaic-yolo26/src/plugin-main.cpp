#include <obs-module.h>

#include "detector.hpp"

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-face-mosaic-yolo26", "en-US")

extern struct obs_source_info face_mosaic_filter_info;
extern void init_face_mosaic_filter_info(void);

bool obs_module_load(void)
{
	init_face_mosaic_filter_info();
	fm_prelaunch_trtx_dlls();
	obs_register_source(&face_mosaic_filter_info);
	fm_log("module loaded (v2 fast pipeline)");
	return true;
}

void obs_module_unload(void)
{
	fm_log("module unloaded");
}
