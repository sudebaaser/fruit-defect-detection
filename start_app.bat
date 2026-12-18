@echo off
cd /d "%~dp0"
set "PY_EXE=%USERPROFILE%\anaconda3\envs\my_env_1\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" -m streamlit run app.py --browser.gatherUsageStats false
) else (
    python -m streamlit run app.py --browser.gatherUsageStats false
)
pause
