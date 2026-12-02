# 🎬 Netflix Customer Insights: Churn Prediction & Segmentation

A full-stack Data Science application that predicts customer churn, segments users using unsupervised learning, and provides personalized retention strategies. Built to solve real-world business problems in the streaming industry.

🔗 **Live Demo:** [Netflix Customer Insights App](https://netflix-customer-churn-analysis.streamlit.app/)

---

## 📖 About The Project

Customer retention is significantly more cost-effective than customer acquisition. This project leverages Machine Learning to identify Netflix subscribers who are at a high risk of churning. 

By combining **Supervised Learning** (Gradient Boosting for Churn Prediction) and **Unsupervised Learning** (KMeans for Customer Segmentation), the application provides actionable, personalized recommendations to the marketing and retention teams.

### 🎯 Key Features
- 🎯 **Single Customer Analysis:** Real-time churn probability and customer segmentation based on user inputs.
- 📊 **Batch Analysis:** Upload a CSV file to process thousands of customer records simultaneously.
- 🧠 **AI-Powered Segmentation:** Groups customers into distinct behavioral clusters (e.g., "Power Basic Users", "Inactive Premium").
- 💼 **Business Dashboard:** Visualizes revenue at risk, churn distribution, and feature importance.
- 🎁 **Personalized Recommendations:** Rule-based engine that suggests targeted discounts or perks based on the user's segment and churn risk.

---

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Frontend / UI:** Streamlit
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (Pipelines, Gradient Boosting, KMeans, PCA)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Deployment:** Streamlit Community Cloud, GitHub

---

## 📁 Project Structure

```text
Customer-Churn-Analysis/
│
├── data/                  # Raw and processed datasets
├── models/                # Saved .joblib models and JSON feature mappings
├── notebooks/             # Jupyter notebooks for EDA, training, and SHAP analysis
├── streamlit_app/         # Streamlit web application
│   ├── app.py             # Main application entry point
│   ├── prediction.py      # Churn prediction logic
│   ├── segmentation.py    # KMeans clustering logic
│   ├── recommendation.py  # Business logic for offers
│   └── batch_results.py   # Batch processing UI
├── requirements.txt       # Python dependencies
└── README.md
```

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.8 or higher
- Git

### Installation Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/FizaPeerkhan/Customer-Churn-Analysis.git
   cd Customer-Churn-Analysis
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run streamlit_app/app.py
   ```

---

## 🧠 Machine Learning Architecture

To ensure production-ready reliability, the machine learning models are built using **Scikit-Learn Pipelines**. 

- **Preprocessing:** A `ColumnTransformer` handles numeric scaling (`StandardScaler`) and categorical encoding (`OneHotEncoder`) automatically.
- **Model:** `GradientBoostingClassifier` optimized via `GridSearchCV`.
- **Serialization:** The entire pipeline (preprocessing + model) is saved as a single `.joblib` file. This prevents data leakage and ensures that inference (prediction) uses the exact same transformations as training.

---

## 📈 Future Improvements

- [ ] Integrate **SHAP values** into the Streamlit UI to show *why* a specific customer is predicted to churn (Explainable AI).
- [ ] Connect to a live database (PostgreSQL/MongoDB) instead of CSV uploads for batch processing.
- [ ] Implement A/B testing tracking for the recommended retention offers.

---

