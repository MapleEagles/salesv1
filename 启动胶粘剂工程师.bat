@echo off
chcp 65001 >nul
call "%~dp0start_app.bat"
exit /b %ERRORLEVEL%
