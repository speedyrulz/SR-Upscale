@echo off
rem Starts SR Upscale in test mode: "Rented GPU" is only simulated. Nothing is rented and nothing is paid.
setlocal DisableDelayedExpansion
if not exist "%~dp0SRUpscale.exe" goto missing
set "SRUP_REMOTE_BACKEND=fake"
start "" "%~dp0SRUpscale.exe"
exit /b

:missing
echo SRUpscale.exe is not in the same folder as this file, so SR Upscale cannot be started.
echo.
echo If you opened this file inside the zip file: extract the whole zip file first,
echo then double-click this file in the extracted folder.
echo.
pause
exit /b 1
