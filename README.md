# Hệ thống gợi ý khối thi (12) – Phân lớp (FastAPI + scikit-learn)

## Tính năng
- Giao diện web nhập điểm, hứng thú và **MBTI (4 trục)**.
- API FastAPI dự đoán khối: A00, A01, B00, C00, D01.
- Script huấn luyện `train_model.py` với **Random/Grid Search** và **Optuna**, hỗ trợ **early stopping** cho XGBoost, log **CSV/MLflow**.

## Cấu trúc
```
reco-khoithi/
├─ app.py
├─ train_model.py
├─ requirements.txt
├─ static/
│  └─ index.html
└─ model.joblib  # sinh sau khi huấn luyện
```

## Cài đặt & chạy
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Huấn luyện (ví dụ MLP + Optuna)
python train_model.py --model mlp --search optuna --n-trials 40 --cv 5

# Chạy web
uvicorn app:app --reload
# Mở http://127.0.0.1:8000
```

## Dữ liệu thật
Tạo `data.csv` với các cột:
```
toan,ly,hoa,sinh,van,su,dia,anh,stem,biosci,social,language,ei,sn,tf,jp,label
```
Giá trị 0..10; `label` ∈ {A00,A01,B00,C00,D01}.

## Docker (tuỳ chọn)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Giấy phép
MIT
