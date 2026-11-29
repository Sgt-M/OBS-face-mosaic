cmake_minimum_required(VERSION 3.20)
project(obs-face-mosaic-yunet VERSION 2.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OBS_SDK "${CMAKE_CURRENT_SOURCE_DIR}/third_party/obs-studio-libobs")
set(OBS_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/obs33/obs.lib")
set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-win-x64-1.27.0")
# headers are the 1.32 generation so the TensorRT-RTX device API is visible;
# older vendored runtimes are handled by the GetApi fallback in detector.cpp
set(ORT_INC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-1.32-headers")

foreach(p IN ITEMS OBS_SDK OBS_LIB ORT_DIR)
  if(NOT EXISTS "${${p}}")
    message(FATAL_ERROR "${p} not found: ${${p}}")
  endif()
endforeach()

# ---- plugin ---------------------------------------------------------
add_library(obs-face-mosaic-yunet MODULE
  src/plugin-main.cpp
  src/filter.cpp
  src/detector.cpp
)
target_include_directories(obs-face-mosaic-yunet PRIVATE "${OBS_SDK}" "${ORT_INC}")
target_compile_definitions(obs-face-mosaic-yunet PRIVATE ORT_API_VERSION=32 ORT_API_MANUAL_INIT=1 FACEMOSAIC_TAG=\"yunet\")
target_link_libraries(obs-face-mosaic-yunet PRIVATE "${OBS_LIB}" "${ORT_DIR}/lib/onnxruntime.lib")
set_target_properties(obs-face-mosaic-yunet PROPERTIES PREFIX "")
target_link_options(obs-face-mosaic-yunet PRIVATE /MAP)

if(MSVC)
  set_target_properties(obs-face-mosaic-yunet PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  target_compile_options(obs-face-mosaic-yunet PRIVATE /W3 /wd4819)
endif()

# ---- dist assembly: OBS 33 new plugin layout ------------------------
set(DIST_DIR "${CMAKE_BINARY_DIR}/dist/obs-face-mosaic-yunet")
add_custom_command(TARGET obs-face-mosaic-yunet POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/data/locale"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/data/models"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:obs-face-mosaic-yunet>" "${DIST_DIR}/obs-face-mosaic-yunet.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ORT_DIR}/lib/onnxruntime.dll" "${DIST_DIR}/onnxruntime.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ORT_DIR}/lib/DirectML.dll" "${DIST_DIR}/DirectML.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ORT_DIR}/lib/onnxruntime_providers_shared.dll" "${DIST_DIR}/onnxruntime_providers_shared.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ORT_DIR}/lib/onnxruntime_providers_cuda.dll" "${DIST_DIR}/onnxruntime_providers_cuda.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_directory
          "${CMAKE_CURRENT_SOURCE_DIR}/third_party/shared-runtimes" "${DIST_DIR}/../_shared-runtimes"
  COMMAND ${CMAKE_COMMAND} -E copy_directory
          "${CMAKE_CURRENT_SOURCE_DIR}/data" "${DIST_DIR}/data"
  COMMENT "Assembling dist/ in OBS 33 flat layout"
)

# ---- detector test harness ------------------------------------------
add_executable(detector_test
  test/detector_test.cpp
  src/detector.cpp
)
target_include_directories(detector_test PRIVATE "${ORT_INC}")
target_link_libraries(detector_test PRIVATE "${ORT_DIR}/lib/onnxruntime.lib")
target_compile_definitions(detector_test PRIVATE FACEMOSAIC_HARNESS=1
						   ORT_API_VERSION=32 ORT_API_MANUAL_INIT=1 FACEMOSAIC_TAG=\"yunet\")
if(MSVC)
  set_target_properties(detector_test PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  target_compile_options(detector_test PRIVATE /W3 /wd4819 /wd4996)
endif()
