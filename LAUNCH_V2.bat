@echo off
setlocal
echo ===========================================
echo    VISION X AI V2: PROFESSIONAL EDITION
echo ===========================================
echo.

:: Get current directory
set PROJECT_DIR=%~dp0
pushd "%PROJECT_DIR%"

:: Check for environment
if not exist "yolo_env\Scripts\activate" (
    echo [ERROR] Virtual environment 'yolo_env' not found!
    echo Looking in: %PROJECT_DIR%yolo_env
    echo.
    echo Please make sure the folder 'yolo_env' exists.
    pause
    exit /b
)

echo [SYSTEM] Activating Neural Environment...
call yolo_env\Scripts\activate

echo [SYSTEM] Verifying Core Dependencies (Streamlit, Plotly, etc.)...
:: Suppress output for clean look
python -m pip install streamlit ultralytics plotly pandas pillow torch torchvision torchaudio >nul 2>&1

echo [SYSTEM] Initializing VisionX V2 Pro...
echo.
echo Application will launch in your default browser.
echo Press Ctrl+C in this terminal to terminate the server.
echo.

:: Launch Streamlit V2
streamlit run vision_x_v2.py --theme.base="dark" --server.port 8889

popd
pause
