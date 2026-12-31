@echo off
rem ---------------------------------------------------------------------------
rem LingxiCoach V4.0 - one click installer wrapper
rem All real work happens in tools\install.ps1 so that errors are logged and the
rem window never closes before you can read the message.
rem ---------------------------------------------------------------------------
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0"

where powershell >nul 2>&1
if errorlevel 1 (
  echo [x] Windows PowerShell not found. Windows 10/11 should have it.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install.ps1" %*
set RC=%ERRORLEVEL%

echo.
if not "%RC%"=="0" (
  echo [x] Installer failed with exit code %RC%.
  echo     Full log: %~dp0install.log
) else (
  echo [ok] Done. Next: double click run_windows.bat
)
echo.
if /I "%1"=="-NoPause" exit /b %RC%
pause
exit /b %RC%
