@echo off
cd /d "%~dp0\.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
echo Starting SmartTrader Pro Dashboard...
"%PY%" -m streamlit run dashboard_v2.py
pause
