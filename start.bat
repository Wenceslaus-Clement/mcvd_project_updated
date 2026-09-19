@echo off
title CMD Insight AI - Microvascular Disease XAI System
color 0A

echo =====================================================
echo  CMD INSIGHT AI - MICROVASCULAR DISEASE XAI SYSTEM
echo =====================================================
echo.

cd /d "%~dp0"

IF NOT EXIST app.py (
    echo ERROR: app.py was not found in this folder.
    echo Please make sure this file is inside the main project folder.
    echo.
    pause
    exit /b 1
)

IF NOT EXIST requirements.txt (
    echo ERROR: requirements.txt was not found.
    echo.
    pause
    exit /b 1
)

python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: Python is not installed or not added to PATH.
    echo Please install Python 3.10 or above and tick "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

echo Creating required folders...
if not exist models mkdir models
if not exist features mkdir features
if not exist sample_data mkdir sample_data
if not exist xai_outputs mkdir xai_outputs

IF NOT EXIST venv (
    echo.
    echo Creating virtual environment...
    python -m venv venv
)

echo.
echo Activating virtual environment...
call venv\Scripts\activate

echo.
echo Installing project requirements...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

IF ERRORLEVEL 1 (
    echo.
    echo ERROR: Requirement installation failed.
    echo Please check your internet connection and try again.
    echo.
    pause
    exit /b 1
)

IF NOT EXIST sample_data\test_ppg.csv (
    echo.
    echo Generating sample PPG file...
    python generate_test_ppg.py
)

IF NOT EXIST models\best_microvascular_model.pkl (
    echo.
    echo ERROR: The trained model file is missing.
    echo Required file: models\best_microvascular_model.pkl
    echo.
    pause
    exit /b 1
)

echo.
echo Starting CMD Insight AI dashboard...
echo Please wait. The browser will open when the dashboard is ready.
echo.
echo Manual link if needed: http://localhost:8501
echo.

start "" powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://localhost:8501'; for ($i=0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 1 | Out-Null; Start-Process $url; exit } catch { Start-Sleep -Seconds 1 } }; Start-Process $url"

python -m streamlit run app.py --server.address=localhost --server.port=8501

pause