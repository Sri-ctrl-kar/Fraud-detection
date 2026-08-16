# src/train.py
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve
)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from src.config import *

def load_and_preprocess():
    df = pd.read_csv(DATA_PATH)

    # Scale Amount and Time — only non-PCA features
    scaler = RobustScaler()
    df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    df['Time_scaled']   = scaler.fit_transform(df[['Time']])
    df = df.drop(['Amount', 'Time'], axis=1)

    X = df.drop('Class', axis=1)
    y = df['Class']

    print(f"Features: {X.shape[1]} | Fraud: {y.sum()} | Legit: {(y==0).sum()}")
    return X, y, scaler

def train_model(X_train, y_train):
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=50
    )
    return model

def evaluate_model(model, X_test, y_test):
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    roc_auc  = roc_auc_score(y_test, y_pred_prob)
    pr_auc   = average_precision_score(y_test, y_pred_prob)

    print(f"\n{'='*50}")
    print(f"ROC-AUC Score : {roc_auc:.4f}")
    print(f"PR-AUC Score  : {pr_auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Legitimate', 'Fraud']))

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'])
    plt.title(f'Confusion Matrix (ROC-AUC: {roc_auc:.3f})')
    plt.savefig('models/confusion_matrix.png', dpi=150)
    plt.show()

    return roc_auc, pr_auc

if __name__ == '__main__':
    import seaborn as sns
    print("Loading data...")
    X, y, scaler = load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("\nTraining XGBoost...")
    model = train_model(X_train, y_train)

    print("\nEvaluating...")
    roc_auc, pr_auc = evaluate_model(model, X_test, y_test)

    # Save model
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\n✓ Model saved to {MODEL_PATH}")
    print(f"✓ Final ROC-AUC: {roc_auc:.4f}")

