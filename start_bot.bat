@echo off
set PROJECT_DIR=C:\Users\HP\Downloads\payment track\PayTrack
set PYTHON_EXE=%PROJECT_DIR%\venv\Scripts\python.exe

cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo ERROR: Could not find project folder %PROJECT_DIR%
    pause
    exit /b 1
)

if not exist "%PYTHON_EXE%" (
    echo ERROR: venv python not found at %PYTHON_EXE%
    echo Did the project folder move? Update PROJECT_DIR in this file.
    pause
    exit /b 1
)

"%PYTHON_EXE%" telegram_bot.py

echo.
echo telegram_bot.py has stopped. Press any key to close this window.
pause >nul
