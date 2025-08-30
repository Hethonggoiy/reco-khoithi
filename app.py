# -*- coding: utf-8 -*-
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / 'model.joblib'
STATIC_DIR = APP_DIR / 'static'

app = FastAPI(title="Gợi ý khối thi (phân lớp)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

payload = joblib.load(MODEL_PATH)
model = payload['pipeline']
FEATURES = payload['features']
LABELS = payload['labels']

class PredictInput(BaseModel):
    # Điểm các môn (0-10)
    toan: float = Field(..., ge=0, le=10)
    ly: float = Field(..., ge=0, le=10)
    hoa: float = Field(..., ge=0, le=10)
    sinh: float = Field(..., ge=0, le=10)
    van: float = Field(..., ge=0, le=10)
    su: float = Field(..., ge=0, le=10)
    dia: float = Field(..., ge=0, le=10)
    anh: float = Field(..., ge=0, le=10)

    # Hứng thú (0-10)
    stem: float = Field(..., ge=0, le=10)
    biosci: float = Field(..., ge=0, le=10)
    social: float = Field(..., ge=0, le=10)
    language: float = Field(..., ge=0, le=10)

    # MBTI trục (0-10): cao = E/N/T/J, thấp = I/S/F/P
    mbti_e: float = Field(..., ge=0, le=10)
    mbti_n: float = Field(..., ge=0, le=10)
    mbti_t: float = Field(..., ge=0, le=10)
    mbti_j: float = Field(..., ge=0, le=10)

    top_k: int = Field(3, ge=1, le=5)

@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / 'index.html')

@app.get('/health')
def health():
    return {"status": "ok"}

@app.post('/predict')
def predict(inp: PredictInput):
    d = inp.model_dump()
    top_k = int(d.pop('top_k', 3))
    X = pd.DataFrame([[d.get(f, 0) for f in FEATURES]], columns=FEATURES)

    try:
        proba = model.predict_proba(X)[0]
    except Exception:
        scores = model.decision_function(X)
        import numpy as np
        e = np.exp(scores - np.max(scores))
        proba = e / e.sum()

    ranked = sorted(zip(LABELS, proba), key=lambda x: x[1], reverse=True)[:top_k]

    WEIGHTS = {
        'A00': {'toan':1.0, 'ly':1.0, 'hoa':1.0, 'mbti_n':0.3, 'mbti_t':0.3, 'mbti_j':0.2},
        'A01': {'toan':1.0, 'ly':1.0, 'anh':1.0, 'mbti_n':0.3, 'mbti_t':0.3},
        'B00': {'toan':1.0, 'hoa':1.0, 'sinh':1.0, 'mbti_j':0.3},
        'C00': {'van':1.0, 'su':1.0, 'dia':1.0, 'mbti_n':0.2},
        'D01': {'toan':1.0, 'van':1.0, 'anh':1.0, 'mbti_n':0.2}
    }
    explanations = []
    row = X.iloc[0].to_dict()
    for label, p in ranked:
        w = WEIGHTS.get(label, {})
        khscore = sum(row.get(k, 0)*v for k, v in w.items())/max(len(w),1)
        explanations.append({
            'khoi': label,
            'prob': round(float(p), 4),
            'khoi_score': round(float(khscore), 2),
            'strong_subjects': sorted(list(w.keys()), key=lambda k: -row.get(k,0))
        })

    return JSONResponse({
        'recommendations': explanations,
        'labels': LABELS,
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
