@echo off
REM ================================================================
REM Image Captioning Dashboard - Virtual Environment Setup Script
REM This script automates the venv creation and dependencies install
REM ================================================================

echo.
echo =====================================================
echo   Image Captioning Dashboard - Setup Script
echo =====================================================
echo.

REM Check if Python is installed
python --version > nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment...
python -m venv venv

if not exist "venv" (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)
echo [OK] Virtual environment created

echo.
echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated

echo.
echo [3/4] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [4/4] Installing dependencies from requirements.txt...
pip install -r requirements.txt

if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo =====================================================
echo   Setup Complete!
echo =====================================================
echo.
echo To run the dashboard:
echo   1. Activate the environment: venv\Scripts\activate.bat
echo   2. Run: streamlit run app.py
echo.
echo The app will open at: http://localhost:8501
echo.
pause
