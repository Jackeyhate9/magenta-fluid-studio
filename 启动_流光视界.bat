@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

title Magenta Fluid Studio - Native Desktop Player

set "WIN_PY=%~dp0.venv-win\Scripts\python.exe"
set "WIN_PYW=%~dp0.venv-win\Scripts\pythonw.exe"
set "APP_SCRIPT=%~dp0desktop_app.py"

if not exist "%WIN_PY%" (
    echo [ERROR] Windows desktop shell venv not found:
    echo   %WIN_PY%
    echo Press any key to close...
    pause >nul
    exit /b 1
)

"%WIN_PY%" -c "import webview" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] pywebview is not installed in .venv-win.
    echo Press any key to close...
    pause >nul
    exit /b 1
)

where wsl.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] wsl.exe was not found on PATH.
    echo Press any key to close...
    pause >nul
    exit /b 1
)

echo Launching Magenta Fluid Studio native desktop player...
if exist "%WIN_PYW%" (
    start "" "%WIN_PYW%" "%APP_SCRIPT%"
    exit /b 0
)

"%WIN_PY%" "%APP_SCRIPT%"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Desktop player exited with code %EXIT_CODE%.
    echo Press any key to close...
    pause >nul
)
exit /b %EXIT_CODE%
