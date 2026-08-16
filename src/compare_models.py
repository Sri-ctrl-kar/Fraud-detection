# src/compare_models.py
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score
)
from xgboost import XGBClassifier
import time
import os
from src.config import DATA_PATH, RANDOM_STATE, XGB_PARAMS

# Load data
df = pd.read_csv(DATA_PATH)
scaler = RobustScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])
df = df.drop(['Amount', 'Time'], axis=1)

X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Define models
models = {
    'Logistic Regression': LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, class_weight='balanced',
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    'XGBoost': XGBClassifier(**XGB_PARAMS),
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = round(time.time() - start, 1)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    results.append({
        'Model'      : name,
        'ROC-AUC'    : round(roc_auc_score(y_test, y_prob), 4),
        'PR-AUC'     : round(average_precision_score(y_test, y_prob), 4),
        'F1 (Fraud)' : round(f1_score(y_test, y_pred), 4),
        'Precision'  : round(precision_score(y_test, y_pred), 4),
        'Recall'     : round(recall_score(y_test, y_pred), 4),
        'Train Time' : f"{train_time}s"
    })
    print(f"  ROC-AUC: {results[-1]['ROC-AUC']} | F1: {results[-1]['F1 (Fraud)']}")

# Results table
results_df = pd.DataFrame(results).set_index('Model')
print("\n" + "="*60)
print("MODEL COMPARISON RESULTS")
print("="*60)
print(results_df.to_string())

# Save comparison chart
os.makedirs('models', exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
metrics = ['ROC-AUC', 'PR-AUC', 'F1 (Fraud)']
colors  = ['#2B7FD4', '#4AB8A0', '#E24B4A']

for ax, metric, color in zip(axes, metrics, colors):
    bars = ax.bar(results_df.index, results_df[metric], color=color, alpha=0.85)
    ax.set_title(metric, fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars, results_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=10)

plt.suptitle('Model Comparison — FraudShield', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('models/model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✓ Saved: models/model_comparison.png")
results_df.to_csv('models/model_comparison.csv')
print("✓ Saved: models/model_comparison.csv")
