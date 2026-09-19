# CMD Insight AI

## Explainable AI for Coronary Microvascular Dysfunction Risk Stratification

CMD Insight AI is a research-based clinical decision-support prototype developed for the early detection and biomarker-derived multi-class risk stratification of Coronary Microvascular Dysfunction (CMD) using Photoplethysmography (PPG) waveform signals.

The system allows a user to upload a PPG waveform CSV file, preprocess the signal, extract hemodynamic biomarkers, predict CMD risk level, and view explainable AI outputs. It is implemented as an interactive Streamlit dashboard and supports both Docker-based deployment and local Windows execution.

> **Medical Disclaimer:** This software is for academic research and decision-support demonstration only. It is not a substitute for professional medical diagnosis, treatment, or clinical judgement.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Purpose of the System](#purpose-of-the-system)
3. [Main Features](#main-features)
4. [System Workflow](#system-workflow)
5. [Project Structure](#project-structure)
6. [Important Files and Folders](#important-files-and-folders)
7. [Input File Format](#input-file-format)
8. [Machine Learning Model](#machine-learning-model)
9. [Explainable AI Components](#explainable-ai-components)
10. [Requirements](#requirements)
11. [Running the System with Docker](#running-the-system-with-docker)
12. [Running the System with Docker Compose](#running-the-system-with-docker-compose)
13. [Running the System Locally on Windows](#running-the-system-locally-on-windows)
14. [Using the Dashboard](#using-the-dashboard)
15. [Expected Outputs](#expected-outputs)
16. [Troubleshooting](#troubleshooting)
17. [Files Excluded from the Client Package](#files-excluded-from-the-client-package)
18. [Development Notes](#development-notes)
19. [Limitations](#limitations)
20. [License and Usage Notice](#license-and-usage-notice)

---

## Project Overview

Coronary Microvascular Dysfunction is a cardiovascular condition involving impaired function of the small coronary vessels. Unlike obstructive coronary artery disease, CMD may not be directly visible through conventional angiography, making early detection and interpretation challenging.

CMD Insight AI addresses this problem by combining:

- PPG signal preprocessing.
- Hemodynamic biomarker extraction.
- Supervised machine learning.
- Multi-class CMD risk stratification.
- Explainable Artificial Intelligence using SHAP and LIME.
- A user-friendly clinical dashboard.

The system is designed as a research prototype to demonstrate how physiological waveform data and explainable machine learning can support CMD risk assessment.

---

## Purpose of the System

The purpose of this system is to provide a transparent AI-based framework that can:

- Accept PPG waveform data from a CSV file.
- Clean and preprocess the uploaded physiological signal.
- Extract clinically relevant hemodynamic biomarkers.
- Predict CMD risk class using a trained machine learning model.
- Explain the prediction using SHAP and LIME.
- Generate a downloadable analysis report.

The system is intended for demonstration, academic research, and client-side evaluation.

---

## Main Features

The dashboard provides the following features:

- Interactive Streamlit web interface.
- Upload of CSV-based PPG waveform files.
- Automatic detection of `PPG` or `Pleth` signal column.
- Signal preprocessing and denoising.
- Peak detection and signal quality assessment.
- Hemodynamic biomarker extraction.
- CMD risk prediction.
- Risk probability distribution.
- SHAP waterfall explanation.
- LIME local explanation.
- Counterfactual insight.
- Biomarker table display.
- Downloadable patient analysis report.
- Docker support for easy deployment.
- Windows `start.bat` support for local execution.

---

## System Workflow

The system follows this workflow:

1. The user uploads a CSV file containing a PPG waveform.
2. The system checks whether the file contains a valid `PPG` or `Pleth` column.
3. The waveform is cleaned and denoised.
4. Systolic peaks and signal features are detected.
5. Hemodynamic biomarkers are extracted from the processed signal.
6. The trained machine learning model predicts CMD risk level.
7. SHAP and LIME explanations are generated.
8. The user reviews the result inside the dashboard.
9. The user can download a text-based analysis report.

---

## Project Structure

The main project folder contains the following important files and folders:

```text
mcvd_project_updated/
│
├── app.py
├── main.py
├── data_loading.py
├── feature_extraction.py
├── generate_test_ppg.py
├── inject_physionet.py
├── modeling.py
├── pipeline.py
├── preprocessing.py
├── XAI_explainability.py
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── start.bat
├── readme.md
├── how_to_run.txt
├── release_manifest.txt
├── system_information.txt
│
├── models/
├── features/
├── sample_data/
└── xai_outputs/
```

---

## Important Files and Folders

### `app.py`

This is the main Streamlit dashboard file. It contains the user interface, file upload logic, signal analysis workflow, prediction display, explainability display, and report download function.

### `preprocessing.py`

This file contains the preprocessing module used to clean and prepare the PPG waveform before feature extraction.

### `feature_extraction.py`

This file contains the hemodynamic biomarker extraction logic. It extracts features such as augmentation index, reflection index, crest time, stiffness index proxy, signal quality, pulse count, and frequency-domain features.

### `modeling.py`

This file contains the model training and evaluation logic used during development.

### `XAI_explainability.py`

This file contains explainability-related functions and outputs used to interpret model predictions.

### `generate_test_ppg.py`

This script generates a realistic sample PPG CSV file for testing the system.

### `models/`

This folder contains the trained model files required by the dashboard. The most important file is:

```text
models/best_microvascular_model.pkl
```

Do not delete this file because the dashboard needs it for prediction.

### `features/`

This folder contains generated feature files and metadata used during testing and demonstration.

### `sample_data/`

This folder contains the sample PPG file that can be used to test the dashboard:

```text
sample_data/test_ppg.csv
```

### `xai_outputs/`

This folder contains explainability output images, SHAP plots, and related explainability result files.

---

## Input File Format

The system accepts CSV files only.

The uploaded CSV file must contain one of the following column names:

```text
PPG
```

or

```text
Pleth
```

Example format:

```csv
PPG
0.512
0.528
0.541
0.556
0.563
```

The system will also accept a CSV file with additional columns, provided that at least one valid signal column exists.

Example:

```csv
Time(s),PPG
0.000,0.512
0.008,0.528
0.016,0.541
0.024,0.556
0.032,0.563
```

A sample test file is included in:

```text
sample_data/test_ppg.csv
```

---

## Machine Learning Model

The system uses a trained machine learning model stored in the `models/` folder.

The required model file is:

```text
models/best_microvascular_model.pkl
```

The model is used to classify the uploaded PPG signal into CMD risk categories based on extracted hemodynamic biomarkers.

The dashboard displays the prediction as one of the following risk interpretations:

- Low Risk of Coronary Microvascular Dysfunction.
- Medium Risk of Coronary Microvascular Dysfunction.
- High Risk of Possible Coronary Microvascular Dysfunction.

The model output should be interpreted as a decision-support result, not as a final medical diagnosis.

---

## Explainable AI Components

The system uses Explainable Artificial Intelligence to improve transparency and interpretability.

### SHAP

SHAP is used to show how each biomarker contributes to the model prediction. The dashboard displays a SHAP waterfall plot and a table of top contributing biomarkers.

### LIME

LIME is used to provide local explanation for the individual uploaded signal. It helps show how specific feature conditions influenced the prediction.

### Counterfactual Insight

The counterfactual section tests whether changes in feature values could alter the model prediction. This gives the user an idea of which biomarkers may influence risk class movement.

---

## Requirements

The Python dependencies are listed in `requirements.txt`.

Main dependencies include:

```text
numpy
pandas
scipy
matplotlib
PyWavelets
scikit-learn
xgboost
imbalanced-learn
shap
wfdb
streamlit
tqdm
joblib
lime
```

Recommended Python version:

```text
Python 3.10 or above
```

For Docker deployment, Python is already provided inside the Docker image.

---

## Running the System with Docker

This is the recommended method for client delivery because it avoids manual dependency installation.

### Step 1: Install Docker Desktop

Install Docker Desktop for Windows and make sure it is running.

### Step 2: Open the Project Folder

Extract the client package ZIP file.

Open PowerShell or Command Prompt inside the extracted folder.

### Step 3: Build the Docker Image

Run:

```bash
docker build -t mcvd-project:latest .
```

### Step 4: Run the Docker Container

Run:

```bash
docker run --rm -p 8501:8501 mcvd-project:latest
```

### Step 5: Open the Dashboard

Open your browser and visit:

```text
http://localhost:8501
```

### Step 6: Stop the System

To stop the system, go back to the PowerShell or Command Prompt window and press:

```text
CTRL + C
```

---

## Running the System with Docker Compose

Docker Compose provides a simpler command for building and running the app.

Open PowerShell or Command Prompt inside the project folder and run:

```bash
docker compose up --build
```

Then open:

```text
http://localhost:8501
```

To stop the system, press:

```text
CTRL + C
```

---

## Running the System Locally on Windows

The system can also be run without Docker.

### Step 1: Install Python

Install Python 3.10 or above.

During installation, make sure you tick:

```text
Add Python to PATH
```

### Step 2: Run the Startup File

Double-click:

```text
start.bat
```

The startup script will:

- Check whether Python is installed.
- Create a virtual environment.
- Install the required dependencies.
- Create required folders.
- Generate a sample PPG file if it is missing.
- Start the Streamlit dashboard.
- Open the dashboard in the browser.

### Step 3: Open the Dashboard Manually if Needed

If the browser does not open automatically, visit:

```text
http://localhost:8501
```

---

## Using the Dashboard

After opening the dashboard:

1. Click the file upload button.
2. Select a CSV file containing a `PPG` or `Pleth` column.
3. Use the provided sample file if needed:

```text
sample_data/test_ppg.csv
```

4. Review the signal quality results.
5. Review the extracted hemodynamic biomarkers.
6. Check the CMD risk prediction.
7. Review the probability distribution.
8. Open the Explainable AI section to view SHAP, LIME, and counterfactual explanations.
9. Go to the Summary tab.
10. Download the analysis report if needed.

---

## Expected Outputs

The dashboard produces the following outputs:

- Raw versus denoised PPG waveform visualization.
- Detected peak count.
- Signal quality score.
- Extracted biomarker table.
- CMD risk classification.
- Risk probability distribution.
- SHAP explanation plot.
- Top SHAP contributing biomarkers.
- LIME local explanation table.
- Counterfactual explanation table.
- Downloadable analysis report.

---

## Troubleshooting

### 1. `app.py was not found`

Make sure you are running the command from the main project folder.

The main project folder should contain:

```text
app.py
requirements.txt
models/
sample_data/
```

### 2. `No trained model found`

Make sure this file exists:

```text
models/best_microvascular_model.pkl
```

If the file is missing, the dashboard cannot make predictions.

### 3. `No PPG waveform column was found`

The uploaded CSV file must contain a column named:

```text
PPG
```

or:

```text
Pleth
```

The column name must be written clearly and should not contain spelling errors.

### 4. `The uploaded signal is too short`

The uploaded waveform does not contain enough samples for reliable analysis. Use a longer PPG signal or test with:

```text
sample_data/test_ppg.csv
```

### 5. Docker command does not work

Make sure Docker Desktop is installed and running before using Docker commands.

You can test Docker with:

```bash
docker --version
```

### 6. Port 8501 is already in use

Another Streamlit app may already be running.

Close the other app or run this command with another port:

```bash
docker run --rm -p 8502:8501 mcvd-project:latest
```

Then open:

```text
http://localhost:8502
```

### 7. Package installation fails during local setup

Check your internet connection and try again.

You can also manually run:

```bash
pip install -r requirements.txt
```

inside an activated virtual environment.

---

## Files Excluded from the Client Package

The following folders are not required for normal client-side use and should not be included in the client package:

```text
.git/
venv/
.venv/
env/
__pycache__/
data/
datasets/
raw_data/
processed_data/
physionet.org/
mimic3wdb-matched/
logs/
checkpoints/
```

These folders may contain raw datasets, virtual environments, Git history, cache files, or development-only files.

---

## Development Notes

During development, the following files may be used for training, testing, or data preparation:

- `modeling.py`
- `pipeline.py`
- `inject_physionet.py`
- `data_loading.py`
- `generate_test_ppg.py`

For client demonstration, the main file is:

```text
app.py
```

The client does not need to retrain the model unless specifically required.

---

## Limitations

This system has the following limitations:

- It is a research prototype.
- It depends on the quality of the uploaded PPG waveform.
- It uses biomarker-derived CMD risk labels rather than physician-confirmed CMD diagnostic labels.
- It does not replace medical consultation.
- It requires further validation with clinically confirmed datasets before real clinical deployment.

---

## License and Usage Notice

This project is provided for academic, research, and demonstration purposes.

The system, model files, source code, and documentation should not be used as a standalone clinical diagnostic tool.

For any clinical application, the system must undergo proper medical validation, regulatory review, and expert clinical assessment.
