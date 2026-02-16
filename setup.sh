#!/bin/bash

# ================================================================
# Image Captioning Dashboard - Virtual Environment Setup Script
# Cross-platform (macOS/Linux) version
# ================================================================

echo ""
echo "====================================================="
echo "  Image Captioning Dashboard - Setup Script"
echo "====================================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 is not installed or not in PATH"
    echo "Please install Python 3.8+ from https://www.python.org"
    exit 1
fi

echo "[1/4] Creating virtual environment..."
python3 -m venv venv

if [ ! -d "venv" ]; then
    echo "ERROR: Failed to create virtual environment"
    exit 1
fi
echo "[OK] Virtual environment created"

echo ""
echo "[2/4] Activating virtual environment..."
source venv/bin/activate
echo "[OK] Virtual environment activated"

echo ""
echo "[3/4] Upgrading pip..."
python -m pip install --upgrade pip

echo ""
echo "[4/4] Installing dependencies from requirements.txt..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo ""
echo "====================================================="
echo "   Setup Complete!"
echo "====================================================="
echo ""
echo "To run the dashboard:"
echo "   1. Activate the environment: source venv/bin/activate"
echo "   2. Run: streamlit run app.py"
echo ""
echo "The app will open at: http://localhost:8501"
echo ""
