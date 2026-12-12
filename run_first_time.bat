@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where python >nul 2>nul
    if errorlevel 1 (
        py -3 -m venv .venv || exit /b 1
    ) else (
        python -m venv .venv || exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
call "%~dp0run.bat"
