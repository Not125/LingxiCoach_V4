@echo off
rem LingxiCoach V4.0 - run wrapper. Real work is in tools\run.ps1
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0"

where powershell >nul 2>&1
if errorlevel 1 (
  echo [x] Windows PowerShell not found.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run.ps1" %*
set RC=%ERRORLEVEL%

if not "%RC%"=="0" (
  echo.
  echo [x] Failed with exit code %RC%. See %~dp0run.log
  pause
)
exit /b %RC%
