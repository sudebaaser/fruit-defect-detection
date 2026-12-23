@echo off
cd /d "%~dp0"
set "PY_EXE=%USERPROFILE%\anaconda3\envs\my_env_1\python.exe"
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start msedge http://localhost:8501"
if exist "%PY_EXE%" (
    "%PY_EXE%" -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
) else (
    python -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
)
pause
