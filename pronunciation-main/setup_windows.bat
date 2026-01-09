@echo off
REM ============================================
REM Pronunciation Assistant - Windows Setup
REM ============================================
REM Automated setup script for Windows users
REM Creates conda environment and installs all dependencies

echo.
echo ============================================
echo Pronunciation Assistant Setup
echo ============================================
echo.

REM Check if conda is installed
where conda >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Conda is not found in PATH!
    echo.
    echo Please install Anaconda or Miniconda first:
    echo   - Anaconda: https://www.anaconda.com/download
    echo   - Miniconda: https://docs.conda.io/en/latest/miniconda.html
    echo.
    echo After installation, restart this script.
    pause
    exit /b 1
)

echo [1/6] Conda detected successfully
echo.

REM Create conda environment
echo [2/6] Creating conda environment 'pronunciation' with Python 3.12...
echo.
call conda create -n pronunciation python=3.12 -y
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create conda environment
    pause
    exit /b 1
)

echo.
echo [3/6] Activating environment...
echo.
call conda activate pronunciation
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to activate environment
    pause
    exit /b 1
)

REM Check for CUDA
echo [4/6] Checking for NVIDIA GPU and CUDA support...
echo.
nvidia-smi >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo NVIDIA GPU detected! Installing PyTorch with CUDA 12.1 support...
    echo.
    call conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
    if %ERRORLEVEL% NEQ 0 (
        echo WARNING: CUDA installation failed. Falling back to CPU version...
        call conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
    )
) else (
    echo No NVIDIA GPU detected. Installing CPU-only version of PyTorch...
    echo.
    call conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
)

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install PyTorch
    pause
    exit /b 1
)

echo.
echo [5/6] Installing additional dependencies from requirements.txt...
echo.
call pip install -r requirements.txt --break-system-packages
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo [6/6] Verifying installation...
echo.
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Installation verification failed
    pause
    exit /b 1
)

echo.
echo ============================================
echo Setup completed successfully!
echo ============================================
echo.
echo Environment name: pronunciation
echo.
echo To activate the environment, run:
echo   conda activate pronunciation
echo.
echo To deactivate the environment, run:
echo   conda deactivate
echo.
echo To run the pronunciation assistant:
echo   conda activate pronunciation
echo   python main.py
echo.
echo ============================================
pause
