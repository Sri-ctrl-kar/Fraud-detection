import sqlite3
import pandas as pd
import os
import sys

# Ensure config can be loaded
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_PATH, MODEL_PATH, SCALER_PATH, RANDOM_STATE, TEST_SIZE
import joblib

DB_PATH = "data/fraud.db"

def setup_database():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please download the dataset and place it in the data/ folder.")
        sys.exit(1)
        
    print("Reading data from CSV...")
    df = pd.read_csv(DATA_PATH)
    
    print(f"Connecting to SQLite database at {DB_PATH}...")
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    
    print("Loading data into 'transactions' table...")
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    
    # Create indexes for performance on queries
    print("Creating indexes on Class and Time columns...")
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_class ON transactions(Class);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_time ON transactions(Time);")
    
    # Generate model_results table if the model has already been trained and saved
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("Model and Scaler found. Generating predictions for SQL model_results table...")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        
        # Prepare feature columns matching train.py
        X = df.drop(columns=['Class'])
        # Scaled non-PCA columns using values to bypass name checks
        X['Amount_scaled'] = scaler.transform(df[['Amount']].values)
        X['Time_scaled']   = scaler.transform(df[['Time']].values)
        X = X.drop(columns=['Amount', 'Time'])
        
        # Reorder columns to match features in training
        # V1-V28 are intact. The train_model expects whatever column order was fed to model.fit
        # In train.py: df['Amount_scaled'], df['Time_scaled'], df.drop(['Amount', 'Time'])
        # The trained model's feature names (if any) will match the X dataframe structure.
        X_df = X[model.feature_names_in_]
        
        print("Running batch predictions...")
        df['predicted_class'] = model.predict(X_df)
        
        print("Saving predictions to 'model_results' table in SQLite...")
        results_df = df[['Class', 'predicted_class']].rename(columns={'Class': 'Class'})
        results_df.to_sql("model_results", conn, if_exists="replace", index=False)
        
    conn.commit()
    conn.close()
    print("Database setup complete successfully!")

if __name__ == "__main__":
    setup_database()
