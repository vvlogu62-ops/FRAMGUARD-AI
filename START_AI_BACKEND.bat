@echo off
cd /d "%~dp0backend"
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if not exist text_embeddings.json (
    python build_text_embeddings.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
python -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
