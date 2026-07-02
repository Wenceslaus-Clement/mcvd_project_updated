@echo off
title Microvascular Disease XAI System
color 0A

echo =====================================================
echo  MICROVASCULAR DISEASE XAI SYSTEM
echo  Automatic Setup and Startup
echo =====================================================
echo.

python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: Python is not installed or not added to PATH.
    echo.
    echo Please install Python 3.10 or above.
    echo IMPORTANT: Tick "Add Python to PATH" during installation.
    echo.
    pause
    exit /b
)

echo Creating required folders...
if not exist models mkdir models
if not exist features mkdir features
if not exist sample_data mkdir sample_data
if not exist data mkdir data
if not exist data\processed mkdir data\processed
if not exist data\logs mkdir data\logs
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
echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing project requirements...
pip install -r requirements.txt

echo.
echo Generating sample PPG file...
python generate_test_ppg.py

IF NOT EXIST models\best_microvascular_model.pkl (
    echo.
    echo Trained model not found.
    echo Checking for feature dataset...

    IF EXIST features\PPG_hemodynamic_features.csv (
        echo Training model using feature dataset...
        python modeling.py --synthetic
    ) ELSE (
        echo.
        echo ERROR: No trained model or feature dataset found.
        echo Please ensure one of these exists:
        echo models\best_microvascular_model.pkl
        echo features\PPG_hemodynamic_features.csv
        echo.
        pause
        exit /b
    )
)

echo.
echo Opening dashboard in browser...
start http://localhost:8501

echo.
echo =====================================================
echo  SETUP COMPLETE
echo =====================================================
echo.
echo When the dashboard opens, upload:
echo sample_data\test_ppg.csv
echo.
echo Do not close this window while using the system.
echo.

streamlit run app.py

pause