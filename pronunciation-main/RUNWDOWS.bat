@echo off
REM Quick launcher for Pronunciation Assistant on Windows

echo ============================================================
echo Pronunciation Assistant - Quick Launcher
echo ============================================================
echo.

REM Activate conda environment
call conda activate pronunciation
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Environment 'pronunciation' not found
    echo.
    echo Please run setup_windows.bat first to install
    pause
    exit /b 1
)

echo Environment activated: pronunciation
echo.
echo Starting application...
echo.

REM Navigate to src directory and run app
cd src
python app.py

pause
