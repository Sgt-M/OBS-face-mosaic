@echo off
setlocal
set BUILD_TYPE=%1
if "%BUILD_TYPE%"=="" set BUILD_TYPE=Release

call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1

if not exist "build\CMakeCache.txt" (
    cmake -B build -G "Visual Studio 18 2026" -A x64 || (echo CONFIGURE FAILED & exit /b 1)
)
cmake --build build --config %BUILD_TYPE% || (echo BUILD FAILED & exit /b 1)
echo.
echo OK: plugin at build\dist\obs-face-mosaic-yolo26\
exit /b 0
