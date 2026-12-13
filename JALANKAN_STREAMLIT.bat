@echo off
cd /d "%~dp0"
set "PYTHON_EXE=C:\Users\ACER\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"
"%PYTHON_EXE%" -m streamlit run app.py
if errorlevel 1 echo Gagal menjalankan Streamlit. Periksa environment Python dan requirements.txt.
pause
