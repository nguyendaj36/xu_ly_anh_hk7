@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Missing .venv. Follow the setup section in README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import tkinter, cv2, torch; from PIL import ImageTk" 2>nul
if errorlevel 1 (
    echo Install the required libraries from requirements.txt before starting.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "%~dp0gui.py"
