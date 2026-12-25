@echo off
rem Builds the SR Upscale desktop application (WinUI 3, C++/WinRT, unpackaged and self-contained) and its launcher.
rem Usage: build-app.cmd [Release|Debug]   (default Release)
rem Output: build\app\<Configuration>\SRUpscale.App.exe and build\launcher\<Configuration>\SRUpscale.exe under the
rem repository root. A Release build is then laid out in RELEASE\ at the repository root, the portable folder that
rem becomes the release: the launcher SRUpscale.exe and licenses\ at the top, the application and everything it loads
rem in res\. Files there that this build does not produce (srupscale-cli.exe, LICENSE, THIRD_PARTY_NOTICES.md, the
rem user's SRUpscale.ini, the models folder) are left alone; what the earlier flat layout kept at the top is removed.
setlocal
set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Release"
set "APPDIR=%~dp0"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo vswhere.exe not found: install Visual Studio 2026 or newer ^(toolset v145^), or its Build Tools, with the C++ desktop workload.
    exit /b 1
)
set "MSBUILD="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.Component.MSBuild Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find MSBuild\**\Bin\amd64\MSBuild.exe`) do (
    if not defined MSBUILD set "MSBUILD=%%i"
)
if not defined MSBUILD (
    echo MSBuild with the C++ tools was not found.
    exit /b 1
)

if not exist "%APPDIR%..\..\third_party\libwebp\src\webp\encode.h" (
    echo Fetching libwebp...
    git -C "%APPDIR%..\.." submodule update --init third_party/libwebp
    if errorlevel 1 (
        echo libwebp is missing. In the repository, run: git submodule update --init third_party/libwebp
        exit /b 1
    )
)

echo Restoring NuGet packages...
"%MSBUILD%" "%APPDIR%SRUpscale.vcxproj" -t:restore -p:RestorePackagesConfig=true -p:Configuration=%CONFIG% -p:Platform=x64 -nologo -v:m
if errorlevel 1 exit /b 1

set "OUT=%APPDIR%..\..\build\app\%CONFIG%"
rem Earlier builds named the application SRUpscale.exe (now the launcher's name) and copied cuBLASLt; those files
rem would otherwise go into res\.
for %%f in (SRUpscale.exe SRUpscale.pdb SRUpscale.exp SRUpscale.lib SRUpscale.pri cublasLt64_13.dll) do if exist "%OUT%\%%f" del /q "%OUT%\%%f"

echo Building %CONFIG%...
"%MSBUILD%" "%APPDIR%SRUpscale.vcxproj" -t:Build -p:Configuration=%CONFIG% -p:Platform=x64 -m -nologo -v:m
if errorlevel 1 exit /b 1

echo Building the launcher...
"%MSBUILD%" "%APPDIR%..\launcher\SRUpscaleLauncher.vcxproj" -t:Build -p:Configuration=%CONFIG% -p:Platform=x64 -nologo -v:m
if errorlevel 1 exit /b 1

if /i not "%CONFIG%"=="Release" (
    echo.
    echo Done: build\app\%CONFIG%\SRUpscale.App.exe, build\launcher\%CONFIG%\SRUpscale.exe
    exit /b 0
)

set "REL=%APPDIR%..\..\RELEASE"
if not exist "%REL%" mkdir "%REL%"
echo Laying out RELEASE...
rem res\ mirrors the build output, without debug symbols, link by-products, settings files, logs, the licence files
rem (the root ones are copied by build.cmd, the Windows App SDK ones go to licenses\) and empty folders. srupengine.dll
rem is copied by the engine build as well and is left in place when this build has none.
robocopy "%OUT%" "%REL%\res" /S /PURGE /XF *.pdb *.lib *.exp *.ilk *.ini *.settings.txt *-log.txt LICENSE THIRD_PARTY_NOTICES.md srupengine.dll /XD licenses /NFL /NDL /NJH /NJS /NP
if errorlevel 8 exit /b 1
if exist "%OUT%\srupengine.dll" copy /y "%OUT%\srupengine.dll" "%REL%\res\" >nul || exit /b 1
robocopy "%OUT%\licenses" "%REL%\licenses" /MIR /NFL /NDL /NJH /NJS /NP
if errorlevel 8 exit /b 1
copy /y "%APPDIR%..\..\build\launcher\%CONFIG%\SRUpscale.exe" "%REL%\SRUpscale.exe" >nul || exit /b 1
rem The earlier flat layout: the application's files at the top level, an engine DLL there, WinUI's language folders.
del /q "%REL%\*.dll" "%REL%\*.winmd" "%REL%\*.pri" "%REL%\*.xbf" "%REL%\RestartAgent.exe" "%REL%\SRUpscale.App.exe" 2>nul
if exist "%REL%\Microsoft.UI.Xaml\" rd /s /q "%REL%\Microsoft.UI.Xaml"
for /d %%d in ("%REL%\*") do if exist "%%d\Microsoft.ui.xaml.dll.mui" rd /s /q "%%d"

echo.
echo Done: RELEASE\SRUpscale.exe (launcher), RELEASE\res\SRUpscale.App.exe
exit /b 0
endlocal
