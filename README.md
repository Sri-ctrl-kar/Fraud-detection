# 🛡️ FraudShield — Real-time Credit Card Fraud Detection

> Built by Srikar Rayaprolu · B.Tech CSE (Data Science) · K.R. Mangalam University

[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9814-green)]()
[![Model](https://img.shields.io/badge/Model-XGBoost-blue)]()
[![Deploy](https://img.shields.io/badge/API-Railway-purple)]()
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)]()

## What it does
Real-time fraud detection on credit card transactions using XGBoost
trained on 284,807 real transactions. Every prediction includes a
SHAP explanation showing exactly why the transaction was flagged.

## Live links
- 🌐 **Dashboard**: https://fraudshield.streamlit.app
- ⚡ **API**: https://fraudshield.up.railway.app
- 📖 **API Docs**: https://fraudshield.up.railway.app/docs

## Results
| Metric | Score |
|---|---|
| ROC-AUC | **0.9814** |
| PR-AUC | **0.8423** |
| Precision (Fraud) | 89% |
| Recall (Fraud) | 81% |

## Tech stack
- **Model**: XGBoost with SMOTE for class imbalance
- **Explainability**: SHAP TreeExplainer
- **API**: FastAPI + Uvicorn
- **Dashboard**: Streamlit + Plotly
- **Deployment**: Railway (API) + Streamlit Cloud (UI)

## Project structure
```
fraud_detection/
├── data/              ← dataset (not committed)
├── src/
│   ├── train.py       ← full training pipeline
│   ├── config.py      ← hyperparameters
│   └── explain.py     ← SHAP explanations
├── app/
│   ├── main.py        ← FastAPI endpoint
│   └── dashboard.py   ← Streamlit UI
├── sql/
│   └── analysis.sql   ← 6 business SQL queries
├── models/            ← saved model + scaler
└── notebooks/
    └── 01_eda.ipynb   ← exploratory analysis
```

## Interview talking points
- Handled 0.17% class imbalance using `scale_pos_weight` in XGBoost
- SHAP explanations make every prediction auditable — production requirement
- REST API means any system can call the model in real-time
- SQL analysis covers rolling fraud rates, time-of-day patterns, amount buckets
