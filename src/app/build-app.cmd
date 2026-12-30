@echo off
rem Builds the SR Upscale desktop application (WinUI 3, C++/WinRT, unpackaged and self-contained) and its launcher.
rem Usage: build-app.cmd [Release|Debug] [old-color|window-tests|face-lab]   (default Release)
rem old-color: with the earlier color methods as well (SRUP_OLD_COLOR), for comparison. It takes the engine of
rem build.cmd release-old-color and has folders of its own: build\app\<Configuration>-old-color, RELEASE-old-color.
rem window-tests: a build that tests of its window can steer (SRUP_WINDOW_TESTS). It goes to the usual folders and must not be released.
rem face-lab: with Small face fix at every scale and the Restore brush (SRUP_FACE_LAB). The usual folders; must not be released.
rem Output: build\app\<Configuration>\SRUpscale.App.exe and build\launcher\<Configuration>\SRUpscale.exe under the
rem repository root. A Release build is then laid out in RELEASE\ at the repository root, the portable folder that
rem becomes the release: the launcher SRUpscale.exe and licenses\ at the top, the application and everything it loads
rem in res\. Files there that this build does not produce (srupscale-cli.exe, LICENSE, THIRD_PARTY_NOTICES.md, the
rem user's SRUpscale.ini, the models folder) are left alone; what the earlier flat layout kept at the top is removed.
setlocal
set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Release"
set "OLD="
set "OLDCOLOR=0"
set "WINDOWTESTS=0"
set "FACELAB=0"
if /i "%~2"=="old-color" (
    set "OLD=-old-color"
    set "OLDCOLOR=1"
) else if /i "%~2"=="window-tests" (
    set "WINDOWTESTS=1"
) else if /i "%~2"=="face-lab" (
    set "FACELAB=1"
) else if not "%~2"=="" (
    echo Unknown option: %~2
    exit /b 1
)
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
if not exist "%APPDIR%..\..\third_party\libjpeg-turbo\src\jpeglib.h" (
    echo Fetching libjpeg-turbo...
    git -C "%APPDIR%..\.." submodule update --init third_party/libjpeg-turbo
    if errorlevel 1 (
        echo libjpeg-turbo is missing. In the repository, run: git submodule update --init third_party/libjpeg-turbo
        exit /b 1
    )
)

echo Restoring NuGet packages...
"%MSBUILD%" "%APPDIR%SRUpscale.vcxproj" -t:restore -p:RestorePackagesConfig=true -p:Configuration=%CONFIG% -p:Platform=x64 -nologo -v:m
if errorlevel 1 exit /b 1

set "OUT=%APPDIR%..\..\build\app\%CONFIG%%OLD%"
rem Earlier builds named the application SRUpscale.exe (now the launcher's name) and copied cuBLASLt; those files
rem would otherwise go into res\.
for %%f in (SRUpscale.exe SRUpscale.pdb SRUpscale.exp SRUpscale.lib SRUpscale.pri cublasLt64_13.dll) do if exist "%OUT%\%%f" del /q "%OUT%\%%f"

echo Building %CONFIG%%OLD%...
"%MSBUILD%" "%APPDIR%SRUpscale.vcxproj" -t:Build -p:Configuration=%CONFIG% -p:Platform=x64 -p:SRUP_OLD_COLOR=%OLDCOLOR% -p:SRUP_WINDOW_TESTS=%WINDOWTESTS% -p:SRUP_FACE_LAB=%FACELAB% -m -nologo -v:m
if errorlevel 1 exit /b 1

echo Building the launcher...
"%MSBUILD%" "%APPDIR%..\launcher\SRUpscaleLauncher.vcxproj" -t:Build -p:Configuration=%CONFIG% -p:Platform=x64 -nologo -v:m
if errorlevel 1 exit /b 1

if /i not "%CONFIG%"=="Release" (
    echo.
    echo Done: build\app\%CONFIG%%OLD%\SRUpscale.App.exe, build\launcher\%CONFIG%\SRUpscale.exe
    exit /b 0
)

set "REL=%APPDIR%..\..\RELEASE%OLD%"
if not exist "%REL%" mkdir "%REL%"
echo Laying out RELEASE%OLD%...
rem res\ mirrors the build output, without debug symbols, link by-products, settings files, logs, the licence files
rem (the root ones are copied by build.cmd, the Windows App SDK ones go to licenses\) and empty folders. srupengine.dll
rem is copied by the engine build as well and is left in place when this build has none.
rem The folders of signals, styles, selection models and color models also hold what the user downloaded: nothing is deleted
rem there. What ships goes in by itself, below. (A signal that is retired one day has to be deleted here by its name.)
robocopy "%OUT%" "%REL%\res" /S /PURGE /XF *.pdb *.lib *.exp *.ilk *.ini *.settings.txt *-log.txt LICENSE THIRD_PARTY_NOTICES.md srupengine.dll /XD licenses signals styles selection color skin adapters colorize /NFL /NDL /NJH /NJS /NP
if errorlevel 8 exit /b 1
set "ASSETS=%APPDIR%..\..\assets"
set "COLORS=faded-prints-1.safetensors"
set "FOLDERS=color signals skin selection"
if defined OLD set "COLORS=*.safetensors"
if defined OLD set "FOLDERS=color signals skin selection adapters colorize"
for %%f in (signal-modern-1 signal-vintage-2) do if exist "%REL%\res\signals\%%f.safetensors" del "%REL%\res\signals\%%f.safetensors"
for %%d in (%FOLDERS%) do if exist "%ASSETS%\%%d\" (
    if "%%d"=="color" (
        robocopy "%ASSETS%\color" "%REL%\res\color" "%COLORS%" /NFL /NDL /NJH /NJS /NP
    ) else (
        robocopy "%ASSETS%\%%d" "%REL%\res\%%d" *.safetensors /NFL /NDL /NJH /NJS /NP
    )
    if errorlevel 8 exit /b 1
)
rem The selection model is too large for the repository: build.cmd package fetches it into build\selection (cmake\fetch-selection.ps1).
set "SELECTION=%APPDIR%..\..\build\selection\selection-1.safetensors"
if exist "%SELECTION%" (
    copy /y "%SELECTION%" "%REL%\res\selection\" >nul || exit /b 1
) else if not exist "%REL%\res\selection\selection-1.safetensors" (
    echo The selection model is not in build\selection, so RELEASE%OLD% has none: Fill offers to download it. build.cmd package adds it.
)
if exist "%OUT%\srupengine.dll" copy /y "%OUT%\srupengine.dll" "%REL%\res\" >nul || exit /b 1
robocopy "%OUT%\licenses" "%REL%\licenses" /MIR /NFL /NDL /NJH /NJS /NP
if errorlevel 8 exit /b 1
copy /y "%APPDIR%..\..\build\launcher\%CONFIG%\SRUpscale.exe" "%REL%\SRUpscale.exe" >nul || exit /b 1
rem The earlier flat layout: the application's files at the top level, an engine DLL there, WinUI's language folders.
del /q "%REL%\*.dll" "%REL%\*.winmd" "%REL%\*.pri" "%REL%\*.xbf" "%REL%\RestartAgent.exe" "%REL%\SRUpscale.App.exe" 2>nul
if exist "%REL%\Microsoft.UI.Xaml\" rd /s /q "%REL%\Microsoft.UI.Xaml"
for /d %%d in ("%REL%\*") do if exist "%%d\Microsoft.ui.xaml.dll.mui" rd /s /q "%%d"

echo.
echo Done: RELEASE%OLD%\SRUpscale.exe (launcher), RELEASE%OLD%\res\SRUpscale.App.exe
exit /b 0
endlocal
