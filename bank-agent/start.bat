@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  py -m venv .venv
  if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m pip install -r requirements.txt
if not exist ".env" copy /Y ".env.example" ".env" >nul

echo Starting Talk2Bank at http://127.0.0.1:8000
python -m uvicorn backend.main:app --reload
