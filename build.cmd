@echo off
rem Builds srupscale-cli.exe and srupengine.dll. Usage: build.cmd [release|release-old-color|dev|ci|package]
rem Finds Visual Studio (or its Build Tools) with vswhere, puts its bundled CMake and Ninja
rem on PATH (another installation's when the newest has none), loads the newest x64 MSVC
rem environment and runs the CMake preset. release also fills the RELEASE folder; package
rem does that and then makes the release archive from it. release-old-color has the earlier
rem color methods as well (SRUP_OLD_COLOR) and fills RELEASE-old-color, for comparison. ci
rem builds the release architectures with the unit tests into build\ci (the engine workflow).
setlocal
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=release"
set "TARGET="
if /i "%PRESET%"=="package" (
  set "PRESET=release"
  set "TARGET=--target package_release"
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo vswhere.exe not found. Install Visual Studio 2022 or newer, or its Build Tools, with the C++ workload.
  exit /b 1
)
set "VSDIR="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if "%VSDIR%"=="" (
  echo No Visual Studio installation with the MSVC x64 tools was found.
  exit /b 1
)
set "CMDIR=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake"
if exist "%CMDIR%\Ninja\ninja.exe" goto have_cmake
rem This Visual Studio has no C++ CMake tools: its compiler, with CMake and Ninja from another installation.
set "CMVS="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -products * -latest -requires Microsoft.VisualStudio.Component.VC.CMake.Project -property installationPath`) do set "CMVS=%%i"
if "%CMVS%"=="" (
  echo Visual Studio's C++ CMake tools were not found. In the Visual Studio Installer, add "C++ CMake tools for Windows" to the C++ workload.
  exit /b 1
)
set "CMDIR=%CMVS%\Common7\IDE\CommonExtensions\Microsoft\CMake"
:have_cmake
set "PATH=%CMDIR%\CMake\bin;%CMDIR%\Ninja;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
  echo vcvars64.bat failed.
  exit /b 1
)
if not exist "%~dp0third_party\cutlass\include\cutlass\cutlass.h" (
  git -C "%~dp0." submodule update --init third_party/cutlass third_party/flash-attention third_party/comfy-kitchen || exit /b 1
)
if not exist "%~dp0third_party\libwebp\src\webp\encode.h" (
  git -C "%~dp0." submodule update --init third_party/libwebp || exit /b 1
)
if not exist "%~dp0third_party\libjpeg-turbo\src\jpeglib.h" (
  git -C "%~dp0." submodule update --init third_party/libjpeg-turbo || exit /b 1
)
rem The script returns at once when build\ffmpeg holds the package it names, and replaces an older one.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cmake\fetch-ffmpeg.ps1" || exit /b 1
pushd "%~dp0"
cmake --preset %PRESET% || (popd & exit /b 1)
cmake --build --preset %PRESET% || (popd & exit /b 1)
if defined TARGET cmake --build --preset %PRESET% %TARGET% || (popd & exit /b 1)
popd
if /i "%PRESET%"=="release" (echo Built RELEASE\srupscale-cli.exe) else if /i "%PRESET%"=="release-old-color" (echo Built RELEASE-old-color\srupscale-cli.exe) else (echo Built build\%PRESET%\bin\srupscale-cli.exe)
