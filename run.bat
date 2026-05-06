@echo off
setlocal

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m rstt.launchers.desktop
    set "exit_code=%errorlevel%"
) else (
    py -3 -m rstt.launchers.desktop
    set "exit_code=%errorlevel%"
)

if not "%exit_code%"=="0" (
    echo.
    echo RSTT_APP exited with code %exit_code%.
    pause
)

exit /b %exit_code%
