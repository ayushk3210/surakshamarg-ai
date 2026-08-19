@echo off
echo ===================================================
echo   Starting SurakshaMarg Dashboard & Driver HUD
echo ===================================================
python -m streamlit run dashboard/app.py --server.port 8501
pause
