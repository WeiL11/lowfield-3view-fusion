@echo off
rem Drag a data folder onto this file, or:  run.bat DATA_FOLDER [method ...]
if not exist "%~1\" (
  echo Drag your data folder onto run.bat, or type:  run.bat DATA_FOLDER [method]
  pause & exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Open Docker Desktop, wait until it says "running", then try again.
  pause & exit /b 1
)
set "DATA=%~f1"
set "OUT=%~dp0results\%~nx1"
if not exist "%OUT%" mkdir "%OUT%"
rem raise this number when the code changes, so everyone rebuilds
set "IMAGE=fuse3v:1.0"
docker image inspect %IMAGE% >nul 2>&1
if errorlevel 1 (
  echo First time: building the program. A few minutes, needs internet.
  docker build -t %IMAGE% "%~dp0."
)
docker image inspect %IMAGE% >nul 2>&1
if errorlevel 1 (
  echo The build failed, see the messages above.
  pause & exit /b 1
)
docker run --rm -v "%DATA%:/data:ro" -v "%OUT%:/out" %IMAGE% %2 %3 %4 %5 %6 %7 %8 %9
if not errorlevel 1 echo Results: %OUT%
pause
