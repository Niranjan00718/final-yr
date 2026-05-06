@echo off
TITLE Drowsiness Detection System Launcher
COLOR 0B
SETLOCAL EnableDelayedExpansion

echo ===================================================
echo   Starting Drowsiness Detection Web Application
echo ===================================================
echo.

:: Get the directory where the batch file is located
set "BASE_DIR=%~dp0"

:: 1. Robust Check for Python Virtual Environment
echo Checking Virtual Environment health...
set "VENV_OK=1"
if not exist "%BASE_DIR%venv\Scripts\python.exe" set "VENV_OK=0"
if "!VENV_OK!"=="1" (
    "%BASE_DIR%venv\Scripts\python.exe" -c "import cv2, flask, flask_socketio, mediapipe, numpy, ultralytics" >nul 2>&1
    if !errorlevel! neq 0 set "VENV_OK=0"
)

if "!VENV_OK!"=="0" (
    echo [WARNING] Virtual environment is missing or broken. Rebuilding automatically...
    if exist "%BASE_DIR%venv" rmdir /S /Q "%BASE_DIR%venv"
    echo Creating virtual environment...
    python -m venv "%BASE_DIR%venv"
    call "%BASE_DIR%venv\Scripts\activate.bat"
    echo Installing dependencies from requirements.txt...
    python -m pip install --upgrade pip
    pip install -r "%BASE_DIR%requirements.txt"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to install dependencies. Please check requirements.txt or your internet connection.
        pause
        exit /b 1
    )
    echo [+] Virtual environment stabilized and ready!
) else (
    echo [+] Virtual environment is healthy!
)

:: 2. Check for Frontend Node Modules
if not exist "%BASE_DIR%frontend\node_modules" (
    echo [ERROR] Frontend dependencies not found at %BASE_DIR%frontend\node_modules
    echo Running npm install in the frontend directory...
    cd /d "%BASE_DIR%frontend"
    call npm install
    if !errorlevel! neq 0 (
        echo [ERROR] npm install failed. Please check your internet connection and try again.
        pause
        exit /b 1
    )
    cd /d "%BASE_DIR%"
)

echo Freeing up required ports to prevent conflicts...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5005') do taskkill /F /PID %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5173') do taskkill /F /PID %%a >nul 2>&1

echo Initialising Backend Server...
:: Start the Flask Backend (Port 5005)
start "Backend - Flask Server" cmd /k "cd /d "%BASE_DIR%" && call venv\Scripts\activate.bat && python server.py"

echo Waiting for backend to warm up... (5s)
timeout /t 5 >nul

echo Initialising Frontend Dashboard...
:: Start the React Frontend (Port 5173)
start "Frontend - Vite Dashboard" cmd /k "cd /d "%BASE_DIR%frontend" && npm run dev"

echo.
echo ---------------------------------------------------
echo   ALL SERVICES ARE LAUNCHING IN SEPARATE WINDOWS
echo ---------------------------------------------------
echo   Dashboard URL : http://localhost:5173
echo   API Health Check: http://localhost:5005/health
echo.
echo   NOTE: Please keep both newly opened windows running.
echo   Close this window if you wish.
echo ---------------------------------------------------
echo.
pause
