$ErrorActionPreference = "Stop"

$PackageName = "MCVD_Client_Package"
$PackageFolder = ".\$PackageName"
$ZipFile = ".\$PackageName.zip"

Write-Host "=====================================================" -ForegroundColor Green
Write-Host " MCVD CLIENT PACKAGE BUILDER" -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Green
Write-Host ""

# Make sure script is running from the project root
if (-not (Test-Path "app.py")) {
    Write-Host "ERROR: app.py was not found." -ForegroundColor Red
    Write-Host "Please run this script from the main project folder." -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path "requirements.txt")) {
    Write-Host "ERROR: requirements.txt was not found." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "start.bat")) {
    Write-Host "ERROR: start.bat was not found." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "Dockerfile")) {
    Write-Host "ERROR: Dockerfile was not found." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "models\best_microvascular_model.pkl")) {
    Write-Host "ERROR: models\best_microvascular_model.pkl was not found." -ForegroundColor Red
    Write-Host "The client package needs this model file to run predictions." -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path "sample_data\test_ppg.csv")) {
    Write-Host "WARNING: sample_data\test_ppg.csv was not found." -ForegroundColor Yellow
    Write-Host "The package will still be created, but the sample upload file may be missing." -ForegroundColor Yellow
}

# Files to include
$RequiredFiles = @(
    "app.py",
    "main.py",
    "data_loading.py",
    "feature_extraction.py",
    "generate_test_ppg.py",
    "inject_physionet.py",
    "modeling.py",
    "pipeline.py",
    "preprocessing.py",
    "XAI_explainability.py",
    "requirements.txt",
    "Dockerfile",
    ".dockerignore",
    "docker-compose.yml",
    "start.bat",
    "readme.md",
    "how_to_run.txt",
    "release_manifest.txt",
    "system_information.txt"
)

# Folders to include
$RequiredFolders = @(
    "models",
    "features",
    "sample_data",
    "xai_outputs"
)

# Remove previous package folder and ZIP
Write-Host "Removing previous package files..." -ForegroundColor Yellow

if (Test-Path $PackageFolder) {
    Remove-Item $PackageFolder -Recurse -Force
    Write-Host "Removed old folder: $PackageFolder"
}

if (Test-Path $ZipFile) {
    Remove-Item $ZipFile -Force
    Write-Host "Removed old ZIP: $ZipFile"
}

# Create fresh package folder
New-Item -ItemType Directory -Path $PackageFolder | Out-Null

Write-Host ""
Write-Host "Copying required files..." -ForegroundColor Yellow

foreach ($file in $RequiredFiles) {
    if (Test-Path $file) {
        Copy-Item $file -Destination $PackageFolder -Force
        Write-Host "Copied file: $file"
    }
    else {
        Write-Host "Optional file missing/skipped: $file" -ForegroundColor DarkYellow
    }
}

Write-Host ""
Write-Host "Copying required folders..." -ForegroundColor Yellow

foreach ($folder in $RequiredFolders) {
    if (Test-Path $folder) {
        Copy-Item $folder -Destination $PackageFolder -Recurse -Force
        Write-Host "Copied folder: $folder"
    }
    else {
        Write-Host "Optional folder missing/skipped: $folder" -ForegroundColor DarkYellow
    }
}

# Remove unnecessary files if they somehow enter the package
Write-Host ""
Write-Host "Cleaning unnecessary files from package..." -ForegroundColor Yellow

$UnwantedItems = @(
    "$PackageFolder\.git",
    "$PackageFolder\venv",
    "$PackageFolder\.venv",
    "$PackageFolder\env",
    "$PackageFolder\__pycache__",
    "$PackageFolder\data",
    "$PackageFolder\datasets",
    "$PackageFolder\raw_data",
    "$PackageFolder\processed_data",
    "$PackageFolder\physionet.org",
    "$PackageFolder\mimic3wdb-matched",
    "$PackageFolder\project_audit.txt",
    "$PackageFolder\project_full_audit.txt",
    "$PackageFolder\inspect_project.ps1",
    "$PackageFolder\inspect_project_contents.ps1",
    "$PackageFolder\inspect_project_contents_fixed.ps1",
    "$PackageFolder\create_client_package.ps1"
)

foreach ($item in $UnwantedItems) {
    if (Test-Path $item) {
        Remove-Item $item -Recurse -Force
        Write-Host "Removed unwanted item: $item"
    }
}

# Create client instruction file
$ClientReadme = @"
CMD INSIGHT AI - CLIENT PACKAGE

This package contains the files required to run the CMD Insight AI Microvascular Disease XAI System.

==================================================
OPTION 1: RUN LOCALLY ON WINDOWS
==================================================

1. Install Python 3.10 or above.

2. During Python installation, tick:

   Add Python to PATH

3. Extract this ZIP file.

4. Open the extracted folder.

5. Double-click:

   start.bat

6. Wait for the system to complete setup.

7. The dashboard should open in your browser.

8. If the browser does not open automatically, visit:

   http://localhost:8501

9. Use this sample file for testing:

   sample_data/test_ppg.csv


==================================================
OPTION 2: RUN WITH DOCKER
==================================================

1. Install Docker Desktop for Windows.

2. Make sure Docker Desktop is open and running.

3. Extract this ZIP file.

4. Open PowerShell or Command Prompt inside the extracted folder.

5. Build the Docker image:

   docker build -t mcvd-project:latest .

6. Run the application:

   docker run --rm -p 8501:8501 mcvd-project:latest

7. Open your browser and visit:

   http://localhost:8501

8. To stop the application, press CTRL + C.


==================================================
OPTION 3: RUN WITH DOCKER COMPOSE
==================================================

1. Open PowerShell or Command Prompt inside the extracted folder.

2. Run:

   docker compose up --build

3. Open your browser and visit:

   http://localhost:8501

4. To stop the application, press CTRL + C.


==================================================
IMPORTANT NOTES
==================================================

Do not delete these folders:

   models
   features
   sample_data
   xai_outputs

The main dashboard file is:

   app.py

The required trained model file is:

   models/best_microvascular_model.pkl

The sample test file is:

   sample_data/test_ppg.csv

This application is a research decision-support prototype. It is not a substitute for professional medical diagnosis, treatment, or clinical judgement.
"@

Set-Content -Path "$PackageFolder\README_CLIENT.txt" -Value $ClientReadme

# Create package manifest
$Manifest = @()
$Manifest += "MCVD CLIENT PACKAGE MANIFEST"
$Manifest += "Generated on: $(Get-Date)"
$Manifest += "Package folder: $PackageFolder"
$Manifest += ""
$Manifest += "Included files and folders:"
$Manifest += "--------------------------------------------------"

Get-ChildItem $PackageFolder -Recurse -Force |
    ForEach-Object {
        $Manifest += $_.FullName.Replace((Resolve-Path $PackageFolder).Path, ".")
    }

Set-Content -Path "$PackageFolder\PACKAGE_MANIFEST.txt" -Value $Manifest

# Create ZIP
Write-Host ""
Write-Host "Creating fresh compressed ZIP package..." -ForegroundColor Green

Compress-Archive -Path "$PackageFolder\*" -DestinationPath $ZipFile -Force

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Green
Write-Host " CLIENT PACKAGE CREATED SUCCESSFULLY" -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Output file:" -ForegroundColor Yellow
Write-Host "$ZipFile" -ForegroundColor Cyan
Write-Host ""
Write-Host "You can now send this ZIP file to your client." -ForegroundColor Green