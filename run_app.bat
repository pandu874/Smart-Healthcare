@echo off
echo ========================================
echo Smart Heart Health Monitoring System
echo ========================================
echo.

REM Check if virtual environment exists
if exist venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Check if packages are installed
python -c "import flask" 2>nul
if errorlevel 1 (
    echo.
    echo ERROR: Required packages not installed!
    echo Please run: pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo.
echo Starting Flask application...
echo Open your browser at: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server
echo.
echo ========================================
echo.

python app.py

pause
