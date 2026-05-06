@echo off
TITLE Driver Drowsiness Detection System Launcher
COLOR 0A
SETLOCAL EnableDelayedExpansion

echo ===================================================
echo   Driver Drowsiness Detection System
echo ===================================================
echo.

:: 1. Robust Check for Python Virtual Environment
echo Checking Virtual Environment health...
set "VENV_OK=1"
if not exist "venv\Scripts\python.exe" set "VENV_OK=0"
if "!VENV_OK!"=="1" (
    "venv\Scripts\python.exe" -c "import cv2, mediapipe, numpy, PyQt5" >nul 2>&1
    if !errorlevel! neq 0 set "VENV_OK=0"
)

if "!VENV_OK!"=="0" (
    echo [WARNING] Virtual environment is missing or broken. Rebuilding automatically...
    if exist "venv" rmdir /S /Q "venv"
    echo Creating virtual environment (this may take a moment)...
    python -m venv venv
    call venv\Scripts\activate.bat
    echo Installing dependencies from requirements.txt...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
    echo [+] Virtual environment stabilized and ready!
) else (
    echo [+] Virtual environment is healthy!
    call venv\Scripts\activate.bat
)

echo.
echo Launching the application...
echo Press Ctrl+C in this window at any time to force quit.
echo.

:: Suppress TensorFlow logs in terminal to keep it clean
set TF_CPP_MIN_LOG_LEVEL=3
set TF_ENABLE_ONEDNN_OPTS=0

:: Run the main application
python main.py

echo.
echo Application closed.
pause
