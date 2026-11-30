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

def predict_churn(user_dict: dict) -> dict:
    """
    Predict churn using the saved sklearn Pipeline.
    The pipeline handles all scaling and encoding automatically!
    """
    # 1. Convert the user's dictionary into a 1-row DataFrame
    # The keys MUST match the column names the model was trained on
    input_df = pd.DataFrame([user_dict])
    
    # 2. Let the pipeline do ALL the preprocessing and prediction
    pred_class = pipeline.predict(input_df)[0]
    pred_proba = pipeline.predict_proba(input_df)[0][1] # Probability of class 1 (Churn)
    
    return {
        "predicted_class": int(pred_class),
        "churn_probability": round(pred_proba * 100, 2)
    }

# Example usage (for testing locally)
if __name__ == "__main__":
    sample_user = {
        'age': 30, 
        'gender': 'Female', 
        'subscription_type': 'Basic',
        'watch_hours': 50, 
        'last_login_days': 5, 
        'region': 'Asia',
        'device': 'Mobile', 
        'payment_method': 'Credit Card',
        'number_of_profiles': 2, 
        'avg_watch_time_per_day': 2.5,
        'favorite_genre': 'Drama'
    }
    result = predict_churn(sample_user)
    print("Churn Prediction:", result)
