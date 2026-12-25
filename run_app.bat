@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Customer Churn Prediction - Streamlit App Launcher
echo ============================================================
echo.

if not exist "app.py" (
    echo [ERROR] Could not find "app.py" in "%~dp0".
    echo Please run this script from the Customer Churn Prediction project root.
    echo.
    pause
    exit /b 1
)

set "PYTHON_EXE="
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "env\Scripts\python.exe" set "PYTHON_EXE=%~dp0env\Scripts\python.exe"

if defined PYTHON_EXE goto :check_streamlit

echo [INFO] No local virtual environment found (.venv, venv, or env).
set "SYS_PYTHON="
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "SYS_PYTHON=python"
if not defined SYS_PYTHON (
    py -3 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "SYS_PYTHON=py -3"
)

if not defined SYS_PYTHON (
    echo [ERROR] Python 3 was not found on this system.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    echo and check "Add Python to PATH" during installation, then try again.
    echo.
    pause
    exit /b 1
)

echo [INFO] Creating local virtual environment in ".venv" using %SYS_PYTHON%...
%SYS_PYTHON% -m venv ".venv"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment ".venv".
    echo.
    pause
    exit /b 1
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment was created, but "%PYTHON_EXE%" was not found.
    echo.
    pause
    exit /b 1
)

if exist "requirements.txt" (
    echo [INFO] Installing dependencies from requirements.txt...
    "%PYTHON_EXE%" -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies from requirements.txt.
        echo.
        pause
        exit /b 1
    )
)

:check_streamlit
echo [INFO] Using Python interpreter: "%PYTHON_EXE%"
"%PYTHON_EXE%" -c "import streamlit" >nul 2>&1
if not errorlevel 1 goto :launch_app

echo [INFO] Streamlit is not installed in this environment.
if not exist "requirements.txt" (
    echo [ERROR] Could not find "requirements.txt" to install Streamlit.
    echo.
    pause
    exit /b 1
)

echo [INFO] Installing dependencies from requirements.txt...
"%PYTHON_EXE%" -m pip install -r "requirements.txt"
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    echo.
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Streamlit still cannot be imported after installation.
    echo.
    pause
    exit /b 1
)

:launch_app
echo [INFO] Starting Streamlit server...
echo [INFO] Press Ctrl+C or close this window to stop the server.
echo.
"%PYTHON_EXE%" -m streamlit run app.py
set "APP_EXIT=%errorlevel%"
if not "%APP_EXIT%"=="0" (
    echo.
    echo [ERROR] Streamlit server exited with code %APP_EXIT%.
    pause
    exit /b %APP_EXIT%
)

endlocal
exit /b 0
