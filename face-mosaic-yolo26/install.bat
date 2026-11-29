@echo off
setlocal
rem Install to OBS 33 new plugin location (requires admin for ProgramData)
set SRC=build\dist\obs-face-mosaic-yolo26
set DST=C:\ProgramData\obs-studio\plugins\obs-face-mosaic-yolo26
if not exist "%SRC%\obs-face-mosaic-yolo26.dll" (echo build first: build.bat & exit /b 1)
rmdir /s /q "%DST%\bin" 2>nul
xcopy /y /e /i "%SRC%" "%DST%" || exit /b 1
if exist "%SRC%\..\_shared-runtimes" xcopy /y /e /i "%SRC%\..\_shared-runtimes" "%DST%\..\_shared-runtimes" || exit /b 1
echo installed to %DST%
echo (old legacy copy at bin\64bit was removed if present; OBS 34 will not load it)
