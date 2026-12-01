import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

from segmentation import assign_cluster
from prediction import predict_churn
from recommendation import recommend_offer
from business_problem import show_business_problem
from batch_results import show_batch_results

# --- Streamlit Page Config ---
st.set_page_config(
    page_title="Netflix Insights", 
    page_icon="🎬", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- PREMIUM DESIGN SYSTEM (Sleek Inputs + Beautiful Result Cards) ---
st.markdown("""
<style>
    /* Hide default Streamlit clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Global Background & Typography */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #141414 100%);
        color: #e0e0e0;
    }
    h1, h2, h3, h4, h5 {
        color: #ffffff !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* COMPACT HEADER */
    .compact-header {
        text-align: center;
        margin: 0.5rem 0 1.5rem 0;
        padding: 0.5rem 0;
    }
    .compact-header .logo {
        font-size: 2rem;
        color: #E50914;
        font-weight: 900;
        letter-spacing: -2px;
        margin: 0;
        line-height: 1;
    }
    .compact-header h1 {
        font-size: 1.6rem;
        margin: 0.4rem 0 0.2rem 0;
        color: #fff;
    }
    .compact-header p {
        color: #888;
        font-size: 0.9rem;
        margin: 0;
    }

    /* Premium Glassmorphism Cards (For Form & Batch) */
    .premium-card {
        background: rgba(25, 25, 25, 0.8);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    /* BEAUTIFUL RESULT CARDS */
    .result-card {
        border-radius: 12px;
        padding: 22px;
        margin: 16px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .segment-card {
        background: linear-gradient(145deg, #1a1a2a 0%, #141414 100%);
        border: 1px solid #007BFF;
        border-left: 5px solid #007BFF;
    }
    .churn-card {
        background: linear-gradient(145deg, #1a2a1a 0%, #141414 100%);
        border: 1px solid #1DB954;
        border-left: 5px solid #1DB954;
    }
    .action-card {
        background: #1a1a1a;
        border: 1px solid #333;
        border-left: 5px solid #FFD700;
    }

    /* FORCE STREAMLIT WIDGETS TO BE DARK & SLEEK */
    div[data-baseweb="select"] > div {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: #fff !important;
        border-radius: 8px !important;
        min-height: 44px !important;
    }
    div[data-baseweb="select"] > div:hover { border-color: #E50914 !important; }
    
    input[type="number"] {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: #fff !important;
        border-radius: 8px !important;
        min-height: 44px !important;
        font-size: 0.95rem !important;
    }
    input[type="number"]:hover { border-color: #E50914 !important; }
    
    label {
        color: #aaa !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }

    /* Modern Underline Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
        background: transparent;
        border-bottom: 1px solid #333;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        background: transparent !important;
        color: #888 !important;
        font-weight: 600;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        padding: 0 8px !important;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        color: #E50914 !important;
        border-bottom: 2px solid #E50914 !important;
        background: transparent !important;
    }

    /* Premium Buttons */
    .stButton > button {
        background: #E50914 !important;
        color: white !important;
        border: none !important;
        padding: 12px 20px !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        width: 100% !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(229, 9, 20, 0.2) !important;
    }
    .stButton > button:hover {
        background: #ff0a16 !important;
        transform: translateY(-2px) !important;
    }

    /* 📱 MOBILE RESPONSIVE */
    @media (max-width: 768px) {
        .compact-header .logo { font-size: 1.5rem; }
        .compact-header h1 { font-size: 1.2rem; }
        .premium-card, .result-card { padding: 16px; }
        .stTabs [data-baseweb="tab"] { font-size: 0.8rem; padding: 0 4px; }
    }
</style>
""", unsafe_allow_html=True)

# --- COMPACT HEADER ---
st.markdown("""
<div class='compact-header'>
    <div class='logo'>N</div>
    <h1>Customer Insights</h1>
    <p>AI-Powered Churn Prediction</p>
</div>
""", unsafe_allow_html=True)

# --- Cluster Insights Dictionary ---
cluster_insights = {
    0: {"title": "Inactive Premium", "desc": "Dormant Premium users. High churn risk."},
    1: {"title": "Active Mobile", "desc": "Highly engaged mobile users. Low risk."},
    2: {"title": "Power Basic", "desc": "Active Basic users with high watch hours."},
    3: {"title": "Semi-active Laptop", "desc": "Moderate engagement, long gaps."}
}

# --- Main Tabs ---
tab1, tab2, tab3 = st.tabs(["Single Analysis", "Batch Analysis", "Business Problem"])

with tab3:
    show_business_problem()

# ==========================================
# TAB 1: SINGLE ANALYSIS
# ==========================================
with tab1:
    with st.container():
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Individual Customer Analysis")
        
        with st.form("analysis_form", clear_on_submit=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Personal & Subscription**")
                age = st.number_input("Age", 10, 80, 30, key="age_single")
                gender = st.selectbox("Gender", ["Male", "Female", "Other"], key="gender_single")
                subscription_type = st.selectbox("Plan", ["Basic", "Standard", "Premium"], key="sub_single")
                region = st.selectbox("Region", ["Africa", "Europe", "Asia", "Oceania", "America"], key="region_single")
                
            with col2:
                st.markdown("**Engagement & Device**")
                watch_hours = st.number_input("Total Watch Hours", min_value=0.0, step=0.1, value=50.0, key="watch_single")
                last_login_days = st.number_input("Days Since Login", 0, 60, 7, key="login_single")
                device = st.selectbox("Primary Device", ["TV", "Mobile", "Tablet", "Laptop"], key="device_single")
                favorite_genre = st.selectbox("Favorite Genre", ["Action", "Drama", "Horror", "Sci-Fi", "Comedy", "Romance"], key="genre_single")
                payment_method = st.selectbox("Payment", ["Gift Card", "Credit Card", "Crypto", "Bank Transfer"], key="payment_single")
                number_of_profiles = st.number_input("Profiles", 1, 5, 1, key="profiles_single")
                avg_watch_time_per_day = st.number_input("Avg Daily Watch (hrs)", min_value=0.0, step=0.1, value=2.5, key="avg_single")
            
            analyze_clicked = st.form_submit_button("Analyze Customer")
        st.markdown("</div>", unsafe_allow_html=True)
    
    if analyze_clicked:
        user_input = pd.DataFrame([[age, gender, subscription_type, watch_hours, last_login_days,
                                    region, device, payment_method, number_of_profiles,
                                    avg_watch_time_per_day, favorite_genre]],
                                columns=["age","gender","subscription_type","watch_hours","last_login_days",
                                         "region","device","payment_method","number_of_profiles",
                                         "avg_watch_time_per_day","favorite_genre"])
        try:
            churn_result = predict_churn(user_input)
            cluster_label = assign_cluster(user_input)
            insight = cluster_insights.get(cluster_label, {"title": "Unknown", "desc": "No info."})
            recommendation = recommend_offer(cluster_label, churn_result['churn_probability'], subscription_type)
            
            # --- BEAUTIFUL RESULT CARDS ---
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class='result-card segment-card'>
                    <h4 style='color: #007BFF; margin: 0 0 8px 0; font-size: 1.1rem;'>🎯 CUSTOMER SEGMENT</h4>
                    <p style='font-weight: 700; font-size: 1.2rem; margin: 0 0 8px 0; color: #fff;'>{insight['title']}</p>
                    <p style='color: #CCC; font-size: 0.95rem; margin: 0; line-height: 1.4;'>{insight['desc']}</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                churn_text = "HIGH CHURN RISK" if churn_result['predicted_class'] == 1 else "LOW CHURN RISK"
                color = "#E50914" if churn_result['predicted_class'] == 1 else "#1DB954"
                icon = "⚠️" if churn_result['predicted_class'] == 1 else "✅"
                # Dynamically change the border color of the churn card based on risk
                border_style = f"border: 1px solid {color}; border-left: 5px solid {color};"
                
                st.markdown(f"""
                <div class='result-card churn-card' style='{border_style}'>
                    <h4 style='color: {color}; margin: 0 0 8px 0; font-size: 1.1rem;'>📊 CHURN PREDICTION</h4>
                    <p style='font-weight: 700; font-size: 1.3rem; color: {color}; margin: 0 0 8px 0;'>{icon} {churn_text}</p>
                    <p style='color: #CCC; font-size: 1rem; margin: 0;'>Probability: <strong style='color: #fff;'>{churn_result['churn_probability']}%</strong></p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class='result-card action-card'>
                <h4 style='color: #FFD700; margin: 0 0 12px 0; font-size: 1.1rem;'>🎁 RECOMMENDED ACTION</h4>
                <p style='font-size: 1.05rem; font-weight: 500; color: #ddd; margin: 0; line-height: 1.5;'>{recommendation}</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"⚠️ Analysis error: {e}")

# ==========================================
# TAB 2: BATCH ANALYSIS
# ==========================================
with tab2:
    with st.container():
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown("### 📊 Batch Customer Analysis")
        st.caption("Upload a CSV file to analyze multiple customers at once.")
        
        uploaded_file = st.file_uploader("Choose CSV file", type=["csv"], label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        cols = ["age", "gender", "subscription_type", "watch_hours", "last_login_days",
                "region", "device", "payment_method", "number_of_profiles",
                "avg_watch_time_per_day", "favorite_genre"]

        def single_row_df(row):
            return pd.DataFrame([row[cols].tolist()], columns=cols)

        with st.spinner('🔄 Processing customer data...'):
            df['segment'] = df.apply(lambda row: assign_cluster(single_row_df(row)), axis=1)
            df['churn_prob'] = df.apply(lambda row: predict_churn(single_row_df(row))['churn_probability'], axis=1)
            df['recommendation'] = df.apply(lambda row: recommend_offer(row['segment'], row['churn_prob'], row['subscription_type']), axis=1)

        st.session_state.processed_batch_data = df
        
        if 'monthly_revenue' not in df.columns:
            df['monthly_revenue'] = 499
        df['revenue_loss'] = (df['churn_prob'] / 100) * df['monthly_revenue']
    
    if 'processed_batch_data' in st.session_state:
        df = st.session_state.processed_batch_data
        show_batch_results(df)
