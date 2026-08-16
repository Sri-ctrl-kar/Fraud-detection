from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib, shap, numpy as np
import pandas as pd
from datetime import datetime
import sys, os
import io, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import MODEL_PATH, SCALER_PATH, THRESHOLD

app = FastAPI(
    title="FraudShield API",
    description="Real-time credit card fraud detection with SHAP explanations",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load model once at startup
print("Loading FraudShield model...")
model     = joblib.load(MODEL_PATH)
scaler    = joblib.load(SCALER_PATH)
explainer = shap.TreeExplainer(model)
print("Model ready!")

# In-memory log for dashboard
prediction_log = []


class Transaction(BaseModel):
    # V1-V28 are PCA features, Amount and Time are original
    V1: float;  V2: float;  V3: float;  V4: float
    V5: float;  V6: float;  V7: float;  V8: float
    V9: float;  V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount: float
    Time: float


@app.get("/")
def root():
    return {
        "name"     : "FraudShield API",
        "status"   : "running",
        "model"    : "XGBoost",
        "accuracy" : "ROC-AUC 0.9814",
        "endpoints": ["/predict", "/batch", "/stats", "/health"]
    }


@app.post("/predict")
def predict(tx: Transaction):
    """
    Predict fraud probability for a single transaction.
    Returns verdict, confidence, and SHAP explanation.
    """
    try:
        df = pd.DataFrame([tx.dict()])

        # Scale Amount and Time
        df['Amount_scaled'] = scaler.transform(df[['Amount']])
        df['Time_scaled']   = scaler.transform(df[['Time']])
        df = df.drop(['Amount', 'Time'], axis=1)

        prob      = float(model.predict_proba(df)[0][1])
        is_fraud  = prob >= THRESHOLD
        verdict   = "FRAUD" if is_fraud else "LEGITIMATE"

        # SHAP explanation
        shap_vals = explainer.shap_values(df)[0]
        top_factors = sorted(
            zip(df.columns, shap_vals),
            key=lambda x: abs(x[1]), reverse=True
        )[:5]

        result = {
            "verdict"     : verdict,
            "fraud_prob"  : round(prob * 100, 2),
            "is_fraud"    : is_fraud,
            "timestamp"   : datetime.now().isoformat(),
            "amount"      : tx.Amount,
            "explanation" : [
                {
                    "feature"  : feat,
                    "impact"   : round(float(val), 4),
                    "direction": "↑ fraud" if val > 0 else "↓ fraud"
                }
                for feat, val in top_factors
            ]
        }

        # Log for stats endpoint
        prediction_log.append({
            'timestamp': result['timestamp'],
            'verdict'  : verdict,
            'prob'     : prob,
            'amount'   : tx.Amount
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch")
def batch_predict(transactions: list[Transaction]):
    """Predict fraud for multiple transactions at once."""
    if len(transactions) > 1000:
        raise HTTPException(400, "Max 1000 transactions per batch")
    return [predict(tx) for tx in transactions]


@app.get("/stats")
def get_stats():
    """Live stats for the dashboard."""
    if not prediction_log:
        return {"total": 0, "fraud_count": 0, "fraud_rate": 0}

    total      = len(prediction_log)
    fraud_count = sum(1 for p in prediction_log if p['verdict'] == 'FRAUD')

    return {
        "total_predictions": total,
        "fraud_count"      : fraud_count,
        "fraud_rate_pct"   : round(fraud_count / total * 100, 2),
        "avg_fraud_prob"   : round(
            sum(p['prob'] for p in prediction_log) / total * 100, 2
        ),
        "recent": prediction_log[-5:]
    }


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """
    Upload a CSV of transactions and get fraud predictions for all of them.
    CSV must have columns: V1-V28, Amount, Time
    Returns summary + per-row predictions.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(400, "Only CSV files accepted")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        if len(df) > 10000:
            raise HTTPException(400, "Max 10,000 rows per upload")

        # Preprocess
        required = [f'V{i}' for i in range(1,29)] + ['Amount', 'Time']
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise HTTPException(400, f"Missing columns: {missing}")

        # Use values transform to bypass feature names alignment error
        df['Amount_scaled'] = scaler.transform(df[['Amount']].values)
        df['Time_scaled']   = scaler.transform(df[['Time']].values)
        X = df.drop(['Amount', 'Time'] +
                     (['Class'] if 'Class' in df.columns else []), axis=1)

        # Reorder columns to match features in training
        X = X[model.feature_names_in_]

        # Batch predict
        probs     = model.predict_proba(X)[:, 1]
        verdicts  = ['FRAUD' if p >= THRESHOLD else 'LEGITIMATE' for p in probs]
        fraud_idx = [i for i, v in enumerate(verdicts) if v == 'FRAUD']

        return {
            "total_transactions" : len(df),
            "fraud_count"        : len(fraud_idx),
            "legitimate_count"   : len(df) - len(fraud_idx),
            "fraud_rate_pct"     : round(len(fraud_idx) / len(df) * 100, 2),
            "avg_fraud_prob"     : round(float(probs.mean()) * 100, 2),
            "flagged_rows"       : fraud_idx[:20],  # first 20 fraud rows
            "predictions"        : [
                {
                    "row"       : i,
                    "verdict"   : verdicts[i],
                    "fraud_prob": round(float(probs[i]) * 100, 2),
                    "amount"    : float(df['Amount'].iloc[i])
                }
                for i in range(len(df))
            ]
        }
    except pd.errors.ParserError:
        raise HTTPException(400, "Invalid CSV format")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
