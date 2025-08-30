@echo off
setlocal
cd /d %~dp0
if not exist .venv (
  py -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt
py train_model.py --model mlp --search optuna --n-trials 40 --cv 5
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
