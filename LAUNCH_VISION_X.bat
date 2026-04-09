@echo off
setlocal
echo ==========================================
echo    VISION X AI: PREMIUM OBJECT DETECTION
echo ==========================================
echo.

:: Get current directory
set PROJECT_DIR=%~dp0
pushd "%PROJECT_DIR%"

:: Check for environment
if not exist "yolo_env\Scripts\activate" (
    echo [ERROR] Virtual environment 'yolo_env' not found in %PROJECT_DIR%!
    echo Please make sure the folder 'yolo_env' exists.
    pause
    exit /b
)

echo [SYSTEM] Activating Neural Environment...
call yolo_env\Scripts\activate

echo [SYSTEM] Verifying Core Dependencies...
python -m pip install streamlit ultralytics plotly pandas altair pillow torch torchvision torchaudio >nul 2>&1

echo [SYSTEM] Initializing Modern Dashboard...
echo.
echo Application will open in your default browser.
echo Press Ctrl+C in this window to stop the server.
echo.

streamlit run vision_x_gui.py --theme.base="dark" --server.port 8888

popd
pause
