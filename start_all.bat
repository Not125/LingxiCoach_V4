@echo off
rem One-click launcher: opens V4 (video analysis) and V3 (virtual robot) in two windows.
rem Keep both black windows open while you use the pages. Close a window (or press Ctrl+C) to stop that service.
setlocal

start "LingxiCoach V4 - http://127.0.0.1:8000" /D "%~dp0." cmd /k run_windows.bat
start "Virtual Lingxi V3 Robot - http://127.0.0.1:5000" /D "%~dp0..\virtual_lingxi_x2_v3_0" cmd /k start_v3.bat

echo.
echo Two service windows are opening. KEEP THEM OPEN while using the web pages.
echo   V4 video analysis : http://127.0.0.1:8000
echo   V3 virtual robot  : http://127.0.0.1:5000
echo.
timeout /t 5 >nul
endlocal
