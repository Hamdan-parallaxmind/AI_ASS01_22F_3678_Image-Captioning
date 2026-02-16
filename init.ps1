&lt;#
Image Captioning Dashboard - Automated Setup
Finds Python, creates venv, installs requirements
#&gt;

param([string]$PythonPath = "")

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Dashboard Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Find Python if not provided
if (-not $PythonPath) {
    Write-Host "[1/4] Searching for Python..." -ForegroundColor Yellow
    
    $searchPaths = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python313\python.exe",
        "C:\Program Files\Python311\python.exe",
        "C:\Program Files\Python310\python.exe"
    )
    
    foreach ($path in $searchPaths) {
        if (Test-Path $path) {
            $PythonPath = $path
            Write-Host "OK: $path" -ForegroundColor Green
            break
        }
    }
    
    if (-not $PythonPath) {
        try {
            $PythonPath = (Get-Command python.exe -ErrorAction Stop).Source
            Write-Host "OK: $PythonPath" -ForegroundColor Green
        } catch {
            Write-Host "ERROR: Python not found" -ForegroundColor Red
            exit 1
        }
    }
}

# Create venv
Write-Host ""
Write-Host "[2/4] Creating virtual environment..." -ForegroundColor Yellow
& $PythonPath -m venv venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: venv creation failed" -ForegroundColor Red
    exit 1
}
Write-Host "OK: venv created" -ForegroundColor Green

# Activate venv
Write-Host ""
Write-Host "[3/4] Activating virtual environment..." -ForegroundColor Yellow
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force | Out-Null
& .\venv\Scripts\Activate.ps1
Write-Host "OK: venv activated" -ForegroundColor Green

# Install requirements
Write-Host ""
Write-Host "[4/4] Installing requirements..." -ForegroundColor Yellow
pip install --upgrade pip --quiet
pip install -r requirements.txt

Write-Host ""
Write-Host "SUCCESS: Setup complete" -ForegroundColor Green
Write-Host ""
Write-Host "Next: Run the dashboard with:" -ForegroundColor Cyan
Write-Host "  streamlit run app.py" -ForegroundColor White
Write-Host ""
