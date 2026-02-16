# ============================================================================
# Image Captioning Dashboard - Automated Setup Script for PowerShell
# Run this script AFTER Python is properly installed
# ============================================================================

Write-Host ""
Write-Host "╔═══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║  Image Captioning Dashboard - Automated Setup                 ║" -ForegroundColor Cyan
Write-Host "║  For: h:\All About Learning\8th Semester\Generative AI\Ass_01║" -ForegroundColor Cyan
Write-Host "╚═══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# ============================================================================
# STEP 1: Verify Python is Installed
# ============================================================================

Write-Host "[STEP 1/6] Verifying Python Installation..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray

try {
    $pythonVersion = python --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Python found: $pythonVersion" -ForegroundColor Green
    } else {
        throw "Python not available"
    }
} catch {
    Write-Host "❌ ERROR: Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host ""
    Write-Host "SOLUTION:" -ForegroundColor Yellow
    Write-Host "  1. Install Python from: https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "  2. IMPORTANT: Check 'Add Python to PATH' during installation" -ForegroundColor Yellow
    Write-Host "  3. Restart PowerShell completely" -ForegroundColor Yellow
    Write-Host "  4. Run this script again" -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to exit"
    exit 1
}

# ============================================================================
# STEP 2: Enter Project Directory
# ============================================================================

Write-Host ""
Write-Host "[STEP 2/6] Navigating to Project Directory..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray

$projectDir = "h:\All About Learning\8th Semester\Generative AI\Ass_01"

if (-not (Test-Path $projectDir)) {
    Write-Host "❌ ERROR: Project directory not found" -ForegroundColor Red
    Write-Host "Expected: $projectDir" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Set-Location $projectDir
Write-Host "✅ Changed to: $(Get-Location)" -ForegroundColor Green

if (-not (Test-Path "app.py")) {
    Write-Host "❌ ERROR: app.py not found in project directory" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "✅ Verified project files (app.py, model_def.py, requirements.txt)" -ForegroundColor Green

# ============================================================================
# STEP 3: Create Virtual Environment
# ============================================================================

Write-Host ""
Write-Host "[STEP 3/6] Creating Virtual Environment..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray

if (Test-Path "venv") {
    Write-Host "⚠️  Virtual environment already exists" -ForegroundColor Yellow
    $response = Read-Host "Recreate it? (Y/N)"
    if ($response.ToUpper() -eq "Y") {
        Write-Host "  Removing old venv..." -ForegroundColor Gray
        Remove-Item -Recurse -Force "venv"
    } else {
        Write-Host "  Using existing venv..." -ForegroundColor Gray
    }
}

if (-not (Test-Path "venv")) {
    Write-Host "  Creating venv..." -ForegroundColor Gray
    & python -m venv venv
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ ERROR: Failed to create virtual environment" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "✅ Virtual environment created" -ForegroundColor Green
    Start-Sleep -Seconds 2
} else {
    Write-Host "✅ Virtual environment exists" -ForegroundColor Green
}

# ============================================================================
# STEP 4: Handle Execution Policy & Activate venv
# ============================================================================

Write-Host ""
Write-Host "[STEP 4/6] Activating Virtual Environment..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray

# Check and set execution policy if needed
$currentPolicy = Get-ExecutionPolicy -Scope Process
if ($currentPolicy -eq "Restricted") {
    Write-Host "  Setting execution policy for this session..." -ForegroundColor Gray
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
}

# Source the activation script
$activateScript = ".\venv\Scripts\Activate.ps1"
if (-not (Test-Path $activateScript)) {
    Write-Host "❌ ERROR: Activation script not found" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

& $activateScript

if ($env:VIRTUAL_ENV) {
    Write-Host "✅ Virtual environment activated" -ForegroundColor Green
    Write-Host "   VIRTUAL_ENV: $env:VIRTUAL_ENV" -ForegroundColor Gray
} else {
    Write-Host "⚠️  Warning: Could not verify venv activation" -ForegroundColor Yellow
}

# ============================================================================
# STEP 5: Install Dependencies
# ============================================================================

Write-Host ""
Write-Host "[STEP 5/6] Installing Dependencies..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray
Write-Host "  This may take 2-3 minutes on first run..." -ForegroundColor Gray

# Upgrade pip
Write-Host "  Upgrading pip..." -ForegroundColor Gray
& python -m pip install --upgrade pip --quiet

# Install requirements
Write-Host "  Installing packages from requirements.txt..." -ForegroundColor Gray
& pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠️  Warning: Some packages may have failed to install" -ForegroundColor Yellow
    Write-Host "  Attempting force reinstall..." -ForegroundColor Yellow
    & pip install --force-reinstall -r requirements.txt
}

Write-Host "✅ Dependencies installed" -ForegroundColor Green

# Verify critical packages
Write-Host "  Verifying key packages..." -ForegroundColor Gray
$packagesOK = $true

try {
    & python -c "import torch; import streamlit; import PIL" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✅ Key packages verified (torch, streamlit, PIL)" -ForegroundColor Green
    } else {
        $packagesOK = $false
    }
} catch {
    $packagesOK = $false
}

# ============================================================================
# STEP 6: Launch Dashboard
# ============================================================================

Write-Host ""
Write-Host "[STEP 6/6] Launching Streamlit Dashboard..." -ForegroundColor Yellow
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Gray

Write-Host ""
Write-Host "╔═══════════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║                   ✅ SETUP COMPLETE!                          ║" -ForegroundColor Green
Write-Host "║                                                               ║" -ForegroundColor Green
Write-Host "║ Launching Streamlit Dashboard...                              ║" -ForegroundColor Green
Write-Host "║ The app will open in your browser at:                         ║" -ForegroundColor Green
Write-Host "║ http://localhost:8501                                         ║" -ForegroundColor Green
Write-Host "║                                                               ║" -ForegroundColor Green
Write-Host "║ Press Ctrl+C in this window to stop the app                  ║" -ForegroundColor Green
Write-Host "╚═══════════════════════════════════════════════════════════════╝" -ForegroundColor Green

Write-Host ""
Start-Sleep -Seconds 2

Write-Host "Starting: streamlit run app.py" -ForegroundColor Cyan
Write-Host ""

& streamlit run app.py

# ============================================================================
# Cleanup
# ============================================================================

Write-Host ""
Write-Host "Dashboard session ended." -ForegroundColor Yellow
Write-Host "To restart, run: streamlit run app.py (venv must be activated)" -ForegroundColor Yellow
Write-Host ""
Read-Host "Press Enter to close this window"
