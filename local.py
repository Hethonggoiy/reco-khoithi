python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py --model mlp --search optuna --n-trials 40 --cv 5
uvicorn app:app --reload
