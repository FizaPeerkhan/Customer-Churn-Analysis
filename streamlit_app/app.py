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

# --- PREMIUM MOBILE-FRIENDLY DESIGN SYSTEM ---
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
    p, label, span {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* COMPACT HEADER */
    .compact-header {
        text-align: center;
        margin: 0.5rem 0 1rem 0;
        padding: 0.5rem 0;
    }
    .compact-header .logo {
        font-size: 1.8rem;
        color: #E50914;
        font-weight: 900;
        letter-spacing: -2px;
        margin: 0;
        line-height: 1;
    }
    .compact-header h1 {
        font-size: 1.5rem;
        margin: 0.3rem 0 0.2rem 0;
        color: #fff;
    }
    .compact-header p {
        color: #888;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Premium Glassmorphism Cards */
    .premium-card {
        background: rgba(25, 25, 25, 0.8);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    /* FORCE STREAMLIT WIDGETS TO BE DARK & SLEEK */
    div[data-baseweb="select"] > div {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: #fff !important;
        border-radius: 8px !important;
        min-height: 44px !important;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #E50914 !important;
    }
    input[type="number"] {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: #fff !important;
        border-radius: 8px !important;
        min-height: 44px !important;
        font-size: 0.95rem !important;
    }
    input[type="number"]:hover {
        border-color: #E50914 !important;
    }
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
    .stTabs [data-baseweb="tab"]:hover {
        color: #fff !important;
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
        box-shadow: 0 6px 20px rgba(229, 9, 20, 0.4) !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(30, 30, 30, 0.5);
        border: 1px solid #333;
        border-radius: 10px;
        padding: 12px;
    }
    div[data-testid="stMetric"] label {
        color: #aaa !important;
        font-size: 0.75rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #fff !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }

    /* 📱 MOBILE RESPONSIVE */
    @media (max-width: 768px) {
        .compact-header .logo { font-size: 1.5rem; }
        .compact-header h1 { font-size: 1.2rem; }
        .compact-header p { font-size: 0.75rem; }
        .premium-card { padding: 14px; border-radius: 12px; }
        .stTabs [data-baseweb="tab"] { font-size: 0.8rem; padding: 0 4px; }
        label { font-size: 0.7rem !important; }
        input[type="number"], div[data-baseweb="select"] > div { min-height: 40px !important; }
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
            # Use 1 column on mobile, 2 on desktop via CSS (Streamlit handles this automatically with 2 cols)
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
            
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Segment", insight['title'])
                st.caption(insight['desc'])
                
            with col2:
                churn_text = "High Risk" if churn_result['predicted_class'] == 1 else "Low Risk"
                color = "#E50914" if churn_result['predicted_class'] == 1 else "#1DB954"
                st.markdown(f"<p style='color:{color}; font-size:0.75rem; text-transform:uppercase; font-weight:600; margin:0;'>Churn Status</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color:{color}; font-size:1.5rem; font-weight:700; margin:0;'>{churn_text}</p>", unsafe_allow_html=True)
                st.caption(f"Probability: {churn_result['churn_probability']}%")
                
            with col3:
                st.metric("Confidence", f"{100 - churn_result['churn_probability']:.1f}%" if churn_result['predicted_class'] == 0 else f"{churn_result['churn_probability']:.1f}%")
                st.caption("Model certainty")
                
            st.markdown("---")
            st.markdown(f"**🎁 Recommended Action:** {recommendation}")
            st.markdown("</div>", unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Analysis error: {e}")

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
        
