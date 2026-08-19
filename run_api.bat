@echo off
echo ===================================================
echo   Starting SurakshaMarg REST API Service
echo ===================================================
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
pause
