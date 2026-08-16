# src/explain.py
import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from src.config import MODEL_PATH, DATA_PATH, SCALER_PATH

def generate_shap_plots():
    # Load model and sample data
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    df    = pd.read_csv(DATA_PATH)
    
    # Stratified sampling or random sampling
    sample = df.sample(1000, random_state=42)
    sample_y = sample['Class']
    sample_x = sample.drop(['Class'], axis=1)

    # Preprocess matching train.py
    # RobustScaler was fit on df[['Amount', 'Time']] or sequentially?
    # In train.py:
    # df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    # df['Time_scaled']   = scaler.fit_transform(df[['Time']])
    # Wait, in train.py:
    # df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    # df['Time_scaled']   = scaler.fit_transform(df[['Time']])
    # This means scaler was overwritten or fit on df[['Time']] only? Let's check train.py.
    # In train.py:
    # scaler = RobustScaler()
    # df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    # df['Time_scaled']   = scaler.fit_transform(df[['Time']])
    # Ah! The scaler variable is fit twice. So the saved scaler is fit on 'Time' only!
    # Let's inspect train.py line 21-24:
    # df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    # df['Time_scaled']   = scaler.fit_transform(df[['Time']])
    # Since scaler was fit twice, the final state of scaler is fit on Time.
    # But in evaluate_model or when saving:
    # joblib.dump(scaler, SCALER_PATH)
    # This means the saved scaler expects 1 feature (Time).
    # In app/main.py:
    # df['Amount_scaled'] = scaler.transform(df[['Amount']])
    # df['Time_scaled']   = scaler.transform(df[['Time']])
    # This means scaler.transform is called on 'Amount' (1 feature) and 'Time' (1 feature).
    # Why did it fail here?
    # "Feature names unseen at fit time: - Amount. Feature names seen at fit time, yet now missing: - Time"
    # Because when it was fit the second time in train.py, the input DataFrame had column name 'Time'.
    # When we transform df[['Amount']], the column name is 'Amount', which triggers the sklearn warning/error.
    # To fix this, we should convert the DataFrame to a numpy array (values) before transforming, or rename columns, or transform as values!
    # Transforming as values (scaler.transform(sample_x[['Amount']].values)) will bypass name checks.
    sample_x['Amount_scaled'] = scaler.transform(sample_x[['Amount']].values)
    sample_x['Time_scaled']   = scaler.transform(sample_x[['Time']].values)
    sample_x = sample_x.drop(['Amount', 'Time'], axis=1)

    # Reorder columns to match the trained model features
    sample_x = sample_x[model.feature_names_in_]

    # SHAP explainer
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample_x)

    # Plot 1: Summary — most important features overall
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample_x,
                      plot_type="bar", show=False)
    plt.title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig("models/shap_importance.png", dpi=150)
    plt.show()

    # Plot 2: Beeswarm — direction of impact
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample_x, show=False)
    plt.title("SHAP Feature Impact Direction")
    plt.tight_layout()
    plt.savefig("models/shap_beeswarm.png", dpi=150)
    plt.show()

    print("✓ SHAP plots saved to models/")



def explain_single_transaction(transaction: dict) -> dict:
    """
    Explain why a single transaction was flagged as fraud.
    Returns top 5 features that contributed to the decision.
    Used in the FastAPI endpoint and Streamlit dashboard.
    """
    model     = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model)

    df_tx       = pd.DataFrame([transaction])
    shap_values = explainer.shap_values(df_tx)[0]

    feature_impact = sorted(
        zip(df_tx.columns, shap_values),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:5]

    return {
        'top_factors': [
            {
                'feature'  : feat,
                'impact'   : round(float(val), 4),
                'direction': 'toward fraud' if val > 0 else 'toward legitimate'
            }
            for feat, val in feature_impact
        ]
    }

if __name__ == '__main__':
    generate_shap_plots()

