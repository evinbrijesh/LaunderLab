@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
set "LL_EXIT=%ERRORLEVEL%"
if not "%LL_EXIT%"=="0" (
  echo.
  echo LaunderLab exited with code %LL_EXIT%.
  pause
)
exit /b %LL_EXIT%
