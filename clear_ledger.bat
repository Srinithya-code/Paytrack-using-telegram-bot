@echo off
set PROJECT_DIR=C:\Users\HP\Downloads\payment track\PayTrack
set PYTHON_EXE=%PROJECT_DIR%\venv\Scripts\python.exe

cd /d "%PROJECT_DIR%"
"%PYTHON_EXE%" clear_ledger.py
pause
