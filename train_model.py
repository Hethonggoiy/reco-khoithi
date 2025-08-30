# -*- coding: utf-8 -*-
"""
Gợi ý khối thi – train script V3
- Mô hình: LogisticRegression / MLP / XGBoost
- Tối ưu: RandomizedSearchCV / GridSearchCV / Optuna
- Thước đo: F1-macro (StratifiedKFold)
- XGBoost hỗ trợ early stopping khi dùng --val-split > 0
- Ghi log: CSV (cv_results_) và MLflow (tuỳ chọn)

Ví dụ:
  python train_model.py --model mlp --search optuna --n-trials 60 --cv 5 --log-csv mlp_optuna.csv
  python train_model.py --model xgb --search random --n-iters 60 --cv 5 --val-split 0.15 --mlflow
  python train_model.py --model logreg --search grid --cv 5 --log-csv logreg_grid.csv
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# XGBoost (optional)
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# Optuna (optional)
try:
    import optuna  # type: ignore
    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False

# MLflow (optional)
try:
    import mlflow  # type: ignore
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False

np.random.seed(42)

# ===== Features & labels =====
SUBJECTS = ['toan','ly','hoa','sinh','van','su','dia','anh']
INTERESTS = ['stem','biosci','social','language']
# MBTI 4 trục: cao = vế đầu (E/N/T/J); thấp = vế sau (I/S/F/P)
MBTI = ['ei','sn','tf','jp']
FEATURES = SUBJECTS + INTERESTS + MBTI
LABELS = ['A00','A01','B00','C00','D01']

DATA_PATH = Path('data.csv')
MODEL_PATH = Path('model.joblib')

# ===== Data generation (synthetic fallback) =====

def _clip01(x):
    return np.clip(x, 0.0, 10.0)

def gen_block(n, means_scores, means_interests, means_mbti, std=1.4):
    Xs = {}
    for s in SUBJECTS:
        Xs[s] = _clip01(np.random.normal(means_scores.get(s,5.0), std, n))
    for i in INTERESTS:
        Xs[i] = _clip01(np.random.normal(means_interests.get(i,5.0), std, n))
    for m in MBTI:
        Xs[m] = _clip01(np.random.normal(means_mbti.get(m,5.0), std, n))
    return pd.DataFrame(Xs)


def make_synthetic(n_each=800):
    a00_scores = {'toan':8.2,'ly':8.0,'hoa':7.8,'sinh':5.5,'van':5.2,'su':5.0,'dia':5.3,'anh':6.0}
    a00_ints = {'stem':8.5,'biosci':5.0,'social':4.8,'language':5.5}
    a00_mbti = {'ei':5.5,'sn':7.8,'tf':8.4,'jp':7.6}

    a01_scores = {'toan':8.0,'ly':8.0,'hoa':6.0,'sinh':5.2,'van':5.5,'su':5.0,'dia':5.2,'anh':8.0}
    a01_ints = {'stem':8.2,'biosci':4.8,'social':5.0,'language':7.8}
    a01_mbti = {'ei':6.0,'sn':7.5,'tf':8.0,'jp':6.8}

    b00_scores = {'toan':7.6,'ly':5.8,'hoa':8.1,'sinh':8.3,'van':5.0,'su':5.0,'dia':5.2,'anh':6.0}
    b00_ints = {'stem':7.6,'biosci':8.6,'social':4.8,'language':5.5}
    b00_mbti = {'ei':5.5,'sn':6.8,'tf':5.8,'jp':7.8}

    c00_scores = {'toan':5.0,'ly':4.8,'hoa':5.0,'sinh':5.4,'van':8.6,'su':8.2,'dia':8.0,'anh':6.0}
    c00_ints = {'stem':4.5,'biosci':4.6,'social':8.8,'language':6.5}
    c00_mbti = {'ei':6.2,'sn':7.6,'tf':4.8,'jp':5.6}

    d01_scores = {'toan':7.6,'ly':5.5,'hoa':5.5,'sinh':5.6,'van':7.6,'su':6.2,'dia':6.2,'anh':8.6}
    d01_ints = {'stem':6.0,'biosci':5.0,'social':6.8,'language':8.8}
    d01_mbti = {'ei':6.8,'sn':7.2,'tf':4.8,'jp':4.8}

    frames = []
    for label, sc, it, mb in [
        ('A00', a00_scores, a00_ints, a00_mbti),
        ('A01', a01_scores, a01_ints, a01_mbti),
        ('B00', b00_scores, b00_ints, b00_mbti),
        ('C00', c00_scores, c00_ints, c00_mbti),
        ('D01', d01_scores, d01_ints, d01_mbti),
    ]:
        df = gen_block(n_each, sc, it, mb)
        df['label'] = label
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    return data.sample(frac=1.0, random_state=42).reset_index(drop=True)


def load_data():
    if DATA_PATH.exists():
        print(f"Đang nạp dữ liệu thật từ {DATA_PATH.resolve()}")
        data = pd.read_csv(DATA_PATH)
    else:
        print("Không tìm thấy data.csv -> sinh dữ liệu synthetic")
        data = make_synthetic(n_each=900)

    missing = [c for c in FEATURES + ['label'] if c not in data.columns]
    if missing:
        raise ValueError(f"Thiếu các cột bắt buộc: {missing}")
    for c in FEATURES:
        data[c] = data[c].clip(0, 10)
    return data

# ===== Model builders & search spaces =====

def build_model(kind: str):
    scoring = make_scorer(f1_score, average='macro')
    if kind == 'logreg':
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=2000, multi_class='multinomial'))
        ])
        param_grid = {
            'clf__C': np.logspace(-2, 2, 7),
            'clf__penalty': ['l2'],
            'clf__solver': ['lbfgs']
        }
        return pipe, param_grid, scoring

    if kind == 'mlp':
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', MLPClassifier(max_iter=500, random_state=42))
        ])
        param_grid = {
            'clf__hidden_layer_sizes': [(64,), (128,), (64,64), (128,64), (128,128)],
            'clf__activation': ['relu', 'tanh'],
            'clf__alpha': np.logspace(-6, -2, 5),
            'clf__learning_rate_init': np.logspace(-4, -2, 5),
            'clf__batch_size': [32, 64, 128]
        }
        return pipe, param_grid, scoring

    if kind == 'xgb':
        if not HAS_XGB:
            raise RuntimeError("Chưa cài xgboost. Vui lòng: pip install xgboost")
        clf = XGBClassifier(
            objective='multi:softprob',
            num_class=len(LABELS),
            tree_method='hist',
            eval_metric='mlogloss',
            random_state=42,
            n_estimators=600
        )
        pipe = Pipeline([('clf', clf)])
        param_grid = {
            'clf__max_depth': [3,4,5,6,8],
            'clf__learning_rate': np.logspace(-2, -0.3, 8),
            'clf__subsample': [0.7, 0.8, 0.9, 1.0],
            'clf__colsample_bytree': [0.6, 0.8, 1.0],
            'clf__min_child_weight': [1, 2, 5, 10],
            'clf__gamma': [0, 0.1, 0.3, 1.0]
        }
        return pipe, param_grid, scoring

    raise ValueError(f"Model không hỗ trợ: {kind}")

# ===== Search runners =====

def run_sklearn_search(search_kind: str, pipe: Pipeline, param_grid: dict, X, y, cv_splits: int, scoring, n_iters: int = 40):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    if search_kind == 'grid':
        search = GridSearchCV(pipe, param_grid, scoring=scoring, cv=cv, n_jobs=-1, verbose=1, refit=True)
    else:
        search = RandomizedSearchCV(pipe, param_grid, n_iter=n_iters, scoring=scoring, cv=cv, n_jobs=-1, verbose=1, refit=True, random_state=42)
    search.fit(X, y)
    return search


def run_optuna(kind: str, X, y, cv_splits: int, n_trials: int):
    if not HAS_OPTUNA:
        raise RuntimeError('Bạn cần: pip install optuna')

    scoring = make_scorer(f1_score, average='macro')
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    def objective(trial):
        if kind == 'mlp':
            hidden = trial.suggest_categorical('hidden', [(64,), (128,), (64,64), (128,64), (128,128)])
            act = trial.suggest_categorical('activation', ['relu','tanh'])
            alpha = trial.suggest_float('alpha', 1e-6, 1e-2, log=True)
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            clf = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', MLPClassifier(hidden_layer_sizes=hidden, activation=act, alpha=alpha,
                                      learning_rate_init=lr, max_iter=600, random_state=42))
            ])
        elif kind == 'xgb':
            if not HAS_XGB:
                raise RuntimeError('Cần cài xgboost')
            max_depth = trial.suggest_int('max_depth', 3, 8)
            lr = trial.suggest_float('learning_rate', 1e-2, 5e-1, log=True)
            subsample = trial.suggest_float('subsample', 0.6, 1.0)
            col = trial.suggest_float('colsample_bytree', 0.6, 1.0)
            mcw = trial.suggest_int('min_child_weight', 1, 10)
            gamma = trial.suggest_float('gamma', 0.0, 1.0)
            clf = Pipeline([('clf', XGBClassifier(
                objective='multi:softprob', num_class=len(LABELS), tree_method='hist', eval_metric='mlogloss',
                random_state=42, n_estimators=700, max_depth=max_depth, learning_rate=lr, subsample=subsample,
                colsample_bytree=col, min_child_weight=mcw, gamma=gamma
            ))])
        else:
            raise RuntimeError('Optuna đang hỗ trợ cho mlp/xgb')

        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(clf, X, y, scoring=scoring, cv=cv, n_jobs=-1)
        return float(scores.mean())

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    return study

# ===== Main =====

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['logreg','mlp','xgb'], default='logreg')
    p.add_argument('--search', choices=['none','random','grid','optuna'], default='none')
    p.add_argument('--n-iters', type=int, default=40, help='Số mẫu khi RandomizedSearchCV')
    p.add_argument('--cv', type=int, default=5, help='Số fold cho CV')
    p.add_argument('--n-trials', type=int, default=60, help='Số trial Optuna')
    p.add_argument('--val-split', type=float, default=0.0, help='Tỷ lệ validation riêng cho early stopping (XGB)')
    p.add_argument('--log-csv', type=str, default='', help='Đường dẫn CSV để lưu cv_results_ nếu có')
    p.add_argument('--mlflow', action='store_true', help='Bật log MLflow nếu khả dụng')
    args = p.parse_args()

    data = load_data()
    X = data[FEATURES]
    y = data['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe, param_grid, scoring = build_model(args.model)

    best_estimator = None
    best_params = None
    best_cv = None

    if args.search in ['random','grid']:
        search = run_sklearn_search(args.search, pipe, param_grid, X_train, y_train, args.cv, scoring, n_iters=args.n_iters)
        best_estimator = search.best_estimator_
        best_params = search.best_params_
        best_cv = float(search.best_score_)
        print('\n=== Tốt nhất (CV) ===')
        print('Best params:', best_params)
        print('Best CV F1-macro:', best_cv)
        if args.log_csv:
            pd.DataFrame(search.cv_results_).to_csv(args.log_csv, index=False)
            print('Đã ghi log CSV ->', Path(args.log_csv).resolve())

    elif args.search == 'optuna':
        study = run_optuna(args.model, X_train, y_train, args.cv, args.n_trials)
        print('\n=== Optuna Best ===')
        print('Params:', study.best_params)
        print('Best F1-macro:', study.best_value)
        best_cv = float(study.best_value)
        if args.model == 'mlp':
            best_estimator = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', MLPClassifier(hidden_layer_sizes=study.best_params['hidden'], activation=study.best_params['activation'],
                                      alpha=study.best_params['alpha'], learning_rate_init=study.best_params['lr'],
                                      max_iter=600, random_state=42))
            ])
        else:  # xgb
            if not HAS_XGB:
                raise RuntimeError('Cần cài xgboost')
            best_estimator = Pipeline([('clf', XGBClassifier(
                objective='multi:softprob', num_class=len(LABELS), tree_method='hist', eval_metric='mlogloss',
                random_state=42, n_estimators=700,
                max_depth=study.best_params['max_depth'], learning_rate=study.best_params['learning_rate'],
                subsample=study.best_params['subsample'], colsample_bytree=study.best_params['colsample_bytree'],
                min_child_weight=study.best_params['min_child_weight'], gamma=study.best_params['gamma']
            ))])
        best_params = study.best_params

    else:
        best_estimator = pipe.fit(X_train, y_train)

    # ===== Fit cuối cùng với early stopping cho XGB (nếu yêu cầu) =====
    model = best_estimator
    if args.model == 'xgb' and args.val_split > 0:
        if not HAS_XGB:
            raise RuntimeError('Cần cài xgboost')
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=args.val_split, stratify=y_train, random_state=42)
        xgb = model.named_steps.get('clf') if hasattr(model, 'named_steps') else None
        if xgb is None:
            raise RuntimeError('Không tìm thấy step clf trong pipeline')
        xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], early_stopping_rounds=60, verbose=True)
    else:
        if hasattr(model, 'fit') and not hasattr(model, 'best_estimator_'):
            model.fit(X_train, y_train)

    # ===== Đánh giá trên tập test =====
    y_pred = model.predict(X_test)
    print('\n=== Báo cáo trên tập kiểm tra ===\n')
    print(classification_report(y_test, y_pred))

    # ===== Lưu mô hình =====
    joblib.dump({'pipeline': model, 'features': FEATURES, 'labels': LABELS}, MODEL_PATH)
    print(f"\nĐã lưu mô hình -> {MODEL_PATH.resolve()}")

    # ===== MLflow logging =====
    if args.mlflow and HAS_MLFLOW:
        mlflow.set_experiment('reco-khoithi')
        with mlflow.start_run(run_name=f"{args.model}-{args.search}"):
            if best_params is not None:
                if isinstance(best_params, dict):
                    mlflow.log_params(best_params)
                else:
                    mlflow.log_params({'best_params': json.dumps(best_params)})
            if best_cv is not None:
                mlflow.log_metric('cv_f1_macro', best_cv)
            mlflow.log_metric('test_f1_macro', f1_score(y_test, y_pred, average='macro'))
            mlflow.sklearn.log_model(model, 'model')

if __name__ == '__main__':
    main()
