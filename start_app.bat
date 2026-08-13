@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "PROJECT_ROOT=%~dp0"
set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
set "LOG_DIR=%PROJECT_ROOT%\logs"
set "LAUNCHER_LOG=%LOG_DIR%\launcher.log"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

echo [%date% %time%] Starting Adhesive Engineer > "%LAUNCHER_LOG%"
echo Project root: %PROJECT_ROOT% >> "%LAUNCHER_LOG%"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_app.ps1" >> "%LAUNCHER_LOG%" 2>>&1
if errorlevel 1 (
    echo.
    echo Start failed. Check logs:
    echo %LAUNCHER_LOG%
    echo %LOG_DIR%\health_check.log
    echo %LOG_DIR%\streamlit.stdout.log
    echo %LOG_DIR%\streamlit.stderr.log
    pause
    exit /b 1
)

echo Adhesive Engineer started.
exit /b 0
