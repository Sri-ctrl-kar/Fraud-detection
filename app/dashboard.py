# app/dashboard.py
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import json

API_URL = "https://fraudshield-api.up.railway.app"

st.set_page_config(
    page_title="FraudShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Dark theme CSS ────────────────────────────────
st.markdown("""
<style>
    .main {
        background-color: #111820;
        color: #E8F0FE;
    }
    .stApp {
        background-color: #111820;
    }
    .stSidebar {
        background-color: #16202A;
    }
    .fraud-box {
        padding: 20px;
        background-color: #3B1B1B;
        border: 1px solid #782D2D;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    .legit-box {
        padding: 20px;
        background-color: #1B3B2B;
        border: 1px solid #2D7848;
        border-radius: 8px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_logo: st.markdown("## 🛡️")
with col_title:
    st.markdown("## FraudShield")
    st.caption("Real-time credit card fraud detection · XGBoost · ROC-AUC 0.9814")

st.divider()

# ── Sidebar — transaction input ───────────────────
st.sidebar.markdown("### 📋 Transaction Details")
st.sidebar.caption("Enter transaction features to check for fraud")

# Sample transactions for demo
sample_legit = {'V1': -1.36, 'V2': -0.07, 'V3': 2.54, 'V4': 1.38,
                'V5': -0.34, 'V6': 0.46, 'V7': 0.24, 'V8': 0.10,
                'V9': 0.36, 'V10': 0.09, 'V11': -0.55, 'V12': -0.62,
                'V13': -0.99, 'V14': -0.31, 'V15': 1.47, 'V16': -0.47,
                'V17': 0.21, 'V18': 0.03, 'V19': 0.40, 'V20': 0.25,
                'V21': -0.02, 'V22': 0.28, 'V23': -0.11, 'V24': 0.07,
                'V25': 0.13, 'V26': -0.19, 'V27': 0.13, 'V28': -0.02,
                'Amount': 149.62, 'Time': 0.0}

sample_fraud = {'V1': -2.31, 'V2': 1.95, 'V3': -1.61, 'V4': 3.99,
                'V5': -0.52, 'V6': 0.70, 'V7': -0.74, 'V8': 0.18,
                'V9': 0.93, 'V10': -0.12, 'V11': -4.05, 'V12': -5.57,
                'V13': -1.01, 'V14': -2.61, 'V15': 1.40, 'V16': -1.50,
                'V17': -5.15, 'V18': 1.17, 'V19': -0.27, 'V20': -0.21,
                'V21': -0.62, 'V22': 0.06, 'V23': 0.21, 'V24': 0.22,
                'V25': 0.09, 'V26': 0.31, 'V27': 0.07, 'V28': -0.37,
                'Amount': 2.69, 'Time': 406.0}

demo_choice = st.sidebar.radio(
    "Quick demo:",
    ["Legitimate transaction", "Fraudulent transaction", "Enter manually"]
)

if demo_choice == "Legitimate transaction":
    tx_data = sample_legit
elif demo_choice == "Fraudulent transaction":
    tx_data = sample_fraud
else:
    tx_data = {f'V{i}': st.sidebar.number_input(f'V{i}', value=0.0,
               format="%.4f") for i in range(1, 29)}
    tx_data['Amount'] = st.sidebar.number_input("Amount ($)", value=100.0)
    tx_data['Time']   = st.sidebar.number_input("Time (seconds)", value=0.0)

if st.sidebar.button("🔍 Analyse Transaction", use_container_width=True):
    with st.spinner("Analysing..."):
        try:
            resp   = requests.post(f"{API_URL}/predict", json=tx_data, timeout=10)
            result = resp.json()
            st.session_state['last_result'] = result
        except Exception as e:
            st.error("API not running. Start with: python app/main.py")

# ── Main panel ────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    tab1, tab2, tab3 = st.tabs([
        "🔍 Single Transaction",
        "📁 Batch CSV Upload",
        "📊 Model Comparison"
    ])

    with tab1:
        st.markdown("### 🎯 Prediction Result")

        if 'last_result' in st.session_state:
            r = st.session_state['last_result']

            if r['is_fraud']:
                st.markdown(f"""
                <div class="fraud-box">
                    <h3 style="color:#FF4B4B; margin:0 0 10px 0;">❌ FRAUD DETECTED</h3>
                    <p style="font-size:18px; margin:5px 0;">Fraud Probability: <strong>{r['fraud_prob']:.1f}%</strong></p>
                    <p style="font-size:16px; margin:5px 0;">Amount: <strong>${r['amount']:.2f}</strong></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-box">
                    <h3 style="color:#00F076; margin:0 0 10px 0;">✅ LEGITIMATE</h3>
                    <p style="font-size:18px; margin:5px 0;">Fraud Probability: <strong>{r['fraud_prob']:.1f}%</strong></p>
                    <p style="font-size:16px; margin:5px 0;">Amount: <strong>${r['amount']:.2f}</strong></p>
                </div>
                """, unsafe_allow_html=True)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=r['fraud_prob'],
                domain={'x': [0,1], 'y': [0,1]},
                title={'text': "Fraud Probability %", 'font': {'color': '#E8F0FE'}},
                gauge={
                    'axis'  : {'range': [0, 100]},
                    'bar'   : {'color': '#C13030' if r['is_fraud'] else '#0D7A55'},
                    'steps' : [
                        {'range': [0, 50],   'color': '#0A1A14'},
                        {'range': [50, 75],  'color': '#1A1208'},
                        {'range': [75, 100], 'color': '#1A0F0F'}
                    ],
                    'threshold': {
                        'line' : {'color': '#C47A1E', 'width': 3},
                        'value': 50
                    }
                },
                number={'suffix': "%", 'font': {'color': '#E8F0FE'}}
            ))
            fig.update_layout(
                paper_bgcolor='#111820', plot_bgcolor='#111820', height=280
            )
            st.plotly_chart(fig, use_container_width=True)

            # SHAP explanation
            st.markdown("#### 🔍 Why this decision?")
            for factor in r['explanation']:
                direction_icon = "🔴" if 'fraud' in factor['direction'] and '↑' in factor['direction'] else "🟢"
                st.markdown(
                    f"{direction_icon} **{factor['feature']}** — impact: "
                    f"`{factor['impact']:+.4f}` ({factor['direction']})"
                )

    with tab2:
        st.markdown("### 📁 Batch Transaction Analysis")
        st.caption("Upload a CSV with columns V1-V28, Amount, Time")

        uploaded = st.file_uploader(
            "Drop your CSV here",
            type=['csv'],
            help="Max 10,000 rows. Must have V1-V28, Amount, Time columns."
        )

        if uploaded is not None:
            with st.spinner("Analysing all transactions..."):
                resp = requests.post(
                    f"{API_URL}/upload-csv",
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
                )
                result = resp.json()

            # Summary metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total",      result['total_transactions'])
            c2.metric("Fraud",      result['fraud_count'],
                       delta=f"{result['fraud_rate_pct']}%",
                       delta_color="inverse")
            c3.metric("Legitimate", result['legitimate_count'])
            c4.metric("Avg Prob",   f"{result['avg_fraud_prob']}%")

            # Results table
            preds_df = pd.DataFrame(result['predictions'])
            preds_df['verdict'] = preds_df['verdict'].apply(
                lambda x: "❌ FRAUD" if x == 'FRAUD' else "✅ LEGIT"
            )
            st.dataframe(
                preds_df.style.apply(
                    lambda row: [
                        'background-color: #1A0F0F' if 'FRAUD' in row['verdict']
                        else '' for _ in row
                    ], axis=1
                ),
                use_container_width=True
            )

            # Download results
            csv_out = preds_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Results CSV",
                csv_out, "fraud_results.csv", "text/csv"
            )

    with tab3:
        st.markdown("### 📊 Model Comparison")
        st.caption("XGBoost vs Random Forest vs Logistic Regression")

        import os
        if os.path.exists('models/model_comparison.png'):
            st.image('models/model_comparison.png', use_column_width=True)
            if os.path.exists('models/model_comparison.csv'):
                df_comp = pd.read_csv('models/model_comparison.csv')
                st.dataframe(df_comp, use_container_width=True)
        else:
            st.info("Run: python3 src/compare_models.py to generate comparison")

with col2:
    st.markdown("### 📊 Live Stats")
    try:
        stats = requests.get(f"{API_URL}/stats", timeout=3).json()
        m1, m2 = st.columns(2)
        m1.metric("Total Checked", stats['total_predictions'])
        m2.metric("Frauds Found",  stats['fraud_count'])
        m1.metric("Fraud Rate",    f"{stats['fraud_rate_pct']}%")
        m2.metric("Avg Prob",      f"{stats['avg_fraud_prob']}%")
    except:
        st.info("Start the API to see live stats")

    st.markdown("### 🧠 Model Info")
    st.json({
        "model"     : "XGBoost",
        "roc_auc"   : "0.9814",
        "pr_auc"    : "0.8423",
        "dataset"   : "284,807 transactions",
        "fraud_rate": "0.173%",
        "features"  : "30 (PCA + Amount + Time)",
        "explainer" : "SHAP TreeExplainer"
    })

