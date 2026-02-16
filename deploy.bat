@echo off
REM ===============================================================================
REM  STREAMLIT DASHBOARD - AUTOMATED DEPLOYMENT & RECOVERY SCRIPT
REM  For Windows PowerShell / Command Prompt
REM ===============================================================================

setlocal enabledelayedexpansion

cls
echo.
echo ===============================================================================
echo    IMAGE CAPTIONING DASHBOARD - AUTOMATED DEPLOYMENT TOOL
echo ===============================================================================
echo.
echo This script will:
echo   1. Locate Python installation
echo   2. Create virtual environment
echo   3. Install all dependencies
echo   4. Launch Streamlit dashboard
echo.
pause

REM ===============================================================================
REM STEP 1: LOCATE PYTHON
REM ===============================================================================

echo.
echo [STEP 1/5] Locating Python Installation...
echo ───────────────────────────────────────────

python --version > nul 2>&1
if errorlevel 1 (
    echo ⚠️  Python not in PATH. Attempting to locate...
    
    REM Try common installation paths
    if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe" (
        set "PYTHON_EXE=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe"
        echo ✅ Found: Python 3.10
    ) else if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe" (
        set "PYTHON_EXE=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe"
        echo ✅ Found: Python 3.11
    ) else if exist "C:\Program Files\Python310\python.exe" (
        set "PYTHON_EXE=C:\Program Files\Python310\python.exe"
        echo ✅ Found: Python 3.10
    ) else if exist "C:\Program Files\Python311\python.exe" (
        set "PYTHON_EXE=C:\Program Files\Python311\python.exe"
        echo ✅ Found: Python 3.11
    ) else (
        echo ❌ ERROR: Python not found in common locations.
        echo.
        echo Solution:
        echo   1. Install Python from https://www.python.org
        echo   2. IMPORTANT: Check "Add Python to PATH" during installation
        echo   3. Run this script again
        echo.
        pause
        exit /b 1
    )
) else (
    set PYTHON_EXE=python
    for /f "tokens=*" %%i in ('python --version') do (
        echo ✅ Python already in PATH: %%i
    )
)

if !PYTHON_EXE!==python (
    python --version
) else (
    "!PYTHON_EXE!" --version
)

REM ===============================================================================
REM STEP 2: NAVIGATE TO PROJECT
REM ===============================================================================

echo.
echo [STEP 2/5] Verifying Project Directory...
echo ────────────────────────────────────────

cd "h:\All About Learning\8th Semester\Generative AI\Ass_01"
if errorlevel 1 (
    echo ❌ ERROR: Cannot navigate to project directory
    echo Expected: h:\All About Learning\8th Semester\Generative AI\Ass_01
    pause
    exit /b 1
)

if not exist "app.py" (
    echo ❌ ERROR: app.py not found in current directory
    echo Current directory: %cd%
    pause
    exit /b 1
)

if not exist "model_def.py" (
    echo ❌ ERROR: model_def.py not found
    pause
    exit /b 1
)

if not exist "requirements.txt" (
    echo ❌ ERROR: requirements.txt not found
    pause
    exit /b 1
)

echo ✅ Project directory verified: %cd%
echo ✅ All required files present (app.py, model_def.py, requirements.txt)

REM ===============================================================================
REM STEP 3: CREATE/VERIFY VIRTUAL ENVIRONMENT
REM ===============================================================================

echo.
echo [STEP 3/5] Setting Up Virtual Environment...
echo ──────────────────────────────────────────

if exist venv (
    echo ℹ️  Virtual environment already exists
    echo ❓ Do you want to recreate it? (Y/N)
    set /p RECREATE=
    if /i "!RECREATE!"=="Y" (
        echo Removing old venv...
        rmdir /s /q venv
        echo Creating fresh venv...
        "!PYTHON_EXE!" -m venv venv
        if errorlevel 1 (
            echo ❌ Failed to create virtual environment
            pause
            exit /b 1
        )
        echo ✅ Virtual environment created
    ) else (
        echo ℹ️  Using existing virtual environment
    )
) else (
    echo Creating new virtual environment...
    "!PYTHON_EXE!" -m venv venv
    if errorlevel 1 (
        echo ❌ Failed to create virtual environment
        echo Please try:
        echo   1. Make sure Python is properly installed
        echo   2. Run as Administrator
        echo   3. Manual command: "!PYTHON_EXE!" -m venv venv
        pause
        exit /b 1
    )
    echo ✅ Virtual environment created
)

REM ===============================================================================
REM STEP 4: INSTALL DEPENDENCIES
REM ===============================================================================

echo.
echo [STEP 4/5] Installing Dependencies...
echo ───────────────────────────────────

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip setuptools wheel > nul
if errorlevel 1 (
    echo ⚠️  Warning: pip upgrade had issues, continuing...
)

echo Installing packages from requirements.txt...
echo This may take 2-3 minutes...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ⚠️  WARNING: Some packages failed to install
    echo Attempting force reinstall...
    pip install --force-reinstall -r requirements.txt
    
    if errorlevel 1 (
        echo ❌ FATAL: Cannot install dependencies
        echo Try the manual recovery steps in DEPLOYMENT_GUIDE.txt
        pause
        exit /b 1
    )
)

echo ✅ All dependencies installed successfully

REM Verify critical packages
echo.
echo Verifying critical packages...
python -c "import torch; print('  ✅ PyTorch:', torch.__version__)" > nul 2>&1
if errorlevel 1 echo ❌ PyTorch import failed

python -c "import streamlit as st; print('  ✅ Streamlit:', st.__version__)" > nul 2>&1
if errorlevel 1 echo ❌ Streamlit import failed

python -c "import torchvision; print('  ✅ TorchVision loaded')" > nul 2>&1
if errorlevel 1 echo ❌ TorchVision import failed

REM ===============================================================================
REM STEP 5: LAUNCH STREAMLIT
REM ===============================================================================

echo.
echo [STEP 5/5] Launching Streamlit Dashboard...
echo ──────────────────────────────────────────

echo.
echo ✅ DEPLOYMENT COMPLETE!
echo.
echo Launching dashboard in 5 seconds...
echo (Dashboard will open in your default browser at http://localhost:8501)
echo.
timeout /t 5 /nobreak

echo Starting: streamlit run app.py
echo.

streamlit run app.py

REM ===============================================================================
REM CLEANUP
REM ===============================================================================

:end
echo.
echo Dashboard session ended.
echo To restart, run:
echo   .\venv\Scripts\activate.bat
echo   streamlit run app.py
echo.
pause
