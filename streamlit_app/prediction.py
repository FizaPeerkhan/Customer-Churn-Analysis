# prediction.py
import pandas as pd
import joblib
import os

# --- Robust Path Handling ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

# Load the ENTIRE pipeline (preprocessing + model bundled together)
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model_pipeline.joblib")
pipeline = joblib.load(MODEL_PATH)

def predict_churn(input_data) -> dict:
    """
    Predict churn using the saved sklearn Pipeline.
    Smartly handles dict, pandas Series, or pandas DataFrame.
    """
    # 1. Ensure we always have a proper 2D DataFrame
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.Series):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = input_data  # It's already a DataFrame, use it directly!
    
    # 2. Let the pipeline do ALL the preprocessing and prediction automatically
    pred_class = pipeline.predict(input_df)[0]
    pred_proba = pipeline.predict_proba(input_df)[0][1] # Probability of class 1 (Churn)
    
    return {
        "predicted_class": int(pred_class),
        "churn_probability": round(pred_proba * 100, 2)
    }
