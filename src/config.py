import os

DATA_PATH    = "data/creditcard.csv"
MODEL_PATH   = "models/fraud_xgb.pkl"
SCALER_PATH  = "models/scaler.pkl"
RANDOM_STATE = 42
TEST_SIZE    = 0.2
THRESHOLD    = 0.5   # fraud probability cutoff

# XGBoost hyperparameters
XGB_PARAMS = {
    'n_estimators'    : 300,
    'max_depth'       : 6,
    'learning_rate'   : 0.05,
    'subsample'       : 0.8,
    'scale_pos_weight': 577,  # handles class imbalance: 284315/492
    'eval_metric'     : 'auc',
    'random_state'    : 42,
    'n_jobs'          : -1
}
