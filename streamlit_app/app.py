import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
    page_title="Netflix Customer Insights", 
    page_icon="🎬", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Premium & Mobile-Friendly Netflix Styling ---
st.markdown("""
<style>
    /* Base Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    
    /* Header Styling */
    .main-header {
        font-size: 2.5rem;
        color: #E50914;
        text-align: center;
        margin-bottom: 0.2rem;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .sub-header {
        color: #FFFFFF;
        border-left: 4px solid #E50914;
        padding-left: 12px;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
    }
    
    /* Premium Cards */
    .metric-card {
        background: linear-gradient(145deg, #1f1f1f 0%, #141414 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: white;
        border: 1px solid #333;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        height: 130px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(229, 9, 20, 0.15);
        border-color: #E50914;
    }
    .section-card {
        background: #1a1a1a;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #333;
        margin: 16px 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    /* Result Messages */
    .success-message, .info-message {
        border-radius: 12px;
        padding: 20px;
        margin: 16px 0;
    }
    .success-message {
        background: linear-gradient(145deg, #1a2a1a 0%, #141414 100%);
        border: 1px solid #1DB954;
    }
    .info-message {
        background: linear-gradient(145deg, #1a1a2a 0%, #141414 100%);
        border: 1px solid #007BFF;
    }
    
    /* Enhanced Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #141414;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #333;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #222;
        border-radius: 8px;
        padding: 0px 16px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #aaa;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        background: #E50914 !important;
        color: white !important;
    }
    
    /* Touch-Friendly Form Inputs */
    .stSelectbox > div > div, .stNumberInput > div > div {
        background-color: #222 !important;
        border: 1px solid #444 !important;
        color: white !important;
        min-height: 48px !important; /* Larger tap target for mobile */
    }
    .stSelectbox > div > div:hover, .stNumberInput > div > div:hover {
        border-color: #E50914 !important;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #E50914 0%, #B81D24 100%) !important;
        color: white !important;
        border: none !important;
        padding: 14px 24px !important; /* Larger tap target */
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        width: 100% !important; /* Full width on mobile */
        transition: all 0.3s ease !important;
    }

    /* 📱 MOBILE RESPONSIVE MEDIA QUERIES */
    @media (max-width: 768px) {
        .main-header { font-size: 1.8rem; }
        .sub-header { font-size: 1.2rem; padding-left: 8px; }
        .metric-card { height: auto; padding: 15px; min-height: 100px; }
        .section-card { padding: 16px; }
        .stTabs [data-baseweb="tab"] { font-size: 0.8rem; padding: 0px 10px; height: 45px; }
    }
</style>
""", unsafe_allow_html=True)

# Configure matplotlib for professional dark theme
plt.rcParams['figure.facecolor'] = '#141414'
plt.rcParams['axes.facecolor'] = '#141414'
plt.rcParams['axes.edgecolor'] = '#444444'
plt.rcParams['axes.labelcolor'] = '#FFFFFF'
plt.rcParams['text.color'] = '#FFFFFF'
plt.rcParams['xtick.color'] = '#CCCCCC'
plt.rcParams['ytick.color'] = '#CCCCCC'
plt.rcParams['grid.color'] = '#333333'
plt.rcParams['font.size'] = 10

# --- Enhanced Header ---
st.markdown("""
<div style='text-align: center; margin-bottom: 2rem; padding: 20px 0;'>
    <div style='font-size: 3rem; color: #E50914; font-weight: 900; letter-spacing: -2px; margin-bottom: 8px;'>N</div>
    <h1 class='main-header'>Netflix Customer Insights</h1>
    <p style='color: #888; font-size: 1rem; font-weight: 500; margin-top: 8px; padding: 0 10px;'>
        Advanced Analytics • Churn Prediction • Personalized Experiences
    </p>
</div>
""", unsafe_allow_html=True)

# --- Cluster Insights Dictionary ---
cluster_insights = {
    0: {"title": "Inactive Premium Tablet Users", "description": "Dormant Premium users with low engagement. High churn risk."},
    1: {"title": "Active Premium Mobile Users", "description": "Highly engaged Premium users on mobile devices. Low churn risk."},
    2: {"title": "Power Basic Desktop Users", "description": "Active Basic users with high watch hours. Moderate churn risk."},
    3: {"title": "Semi-active Premium Laptop Users", "description": "Moderate engagement with long gaps between sessions."}
}

# --- Main Content with Tabs ---
tab1, tab2, tab3 = st.tabs(["🎯 Single Analysis", "📊 Batch Analysis", "💼 Business Problem"])

with tab3:
    show_business_problem()

# ==========================================
# TAB 1: SINGLE ANALYSIS
# ==========================================
with tab1:
    st.markdown("<h3 class='sub-header'>Individual Customer Analysis</h3>", unsafe_allow_html=True)
    
    with st.form("analysis_form", clear_on_submit=False):
        # Changed to 2 columns: stacks perfectly on mobile, looks great on desktop
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**👤 Personal Details**")
            age = st.number_input("Age", 10, 80, 30, key="age_single")
            gender = st.selectbox("Gender", ["Male", "Female", "Other"], key="gender_single")
            region = st.selectbox("Region", ["Africa", "Europe", "Asia", "Oceania", "America"], key="region_single")
            number_of_profiles = st.number_input("Number of Profiles", 1, 5, 1, key="profiles_single")
            
        with col2:
            st.markdown("**💳 Subscription & Engagement**")
            subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"], key="sub_single")
            device = st.selectbox("Primary Device", ["TV", "Mobile", "Tablet", "Laptop"], key="device_single")
            payment_method = st.selectbox("Payment Method", ["Gift Card", "Credit Card", "Crypto", "Bank Transfer"], key="payment_single")
            favorite_genre = st.selectbox("Favorite Genre", ["Action", "Drama", "Horror", "Sci-Fi", "Comedy", "Romance"], key="genre_single")
            watch_hours = st.number_input("Total Watch Hours", min_value=0.0, step=0.1, value=50.0, key="watch_single")
            avg_watch_time_per_day = st.number_input("Avg Watch Time (hrs)", min_value=0.0, step=0.1, value=2.5, key="avg_single")
            last_login_days = st.number_input("Days Since Last Login", 0, 60, 7, key="login_single")
        
        analyze_clicked = st.form_submit_button("🚀 ANALYZE CUSTOMER")
    
    if analyze_clicked:
        user_input = pd.DataFrame([[age, gender, subscription_type, watch_hours, last_login_days,
                                    region, device, payment_method, number_of_profiles,
                                    avg_watch_time_per_day, favorite_genre]],
                                columns=["age","gender","subscription_type","watch_hours","last_login_days",
                                         "region","device","payment_method","number_of_profiles",
                                         "avg_watch_time_per_day","favorite_genre"])
        try:
            # Stack results vertically on mobile by default
            churn_result = predict_churn(user_input)
            cluster_label = assign_cluster(user_input)
            insight = cluster_insights.get(cluster_label, {"title": "Unknown", "description": "No info."})
            
            col1, col2 = st.columns(2) # Stacks to 1 column on mobile
            
            with col1:
                st.markdown(f"""
                <div class='info-message'>
                    <h4 style='color: #007BFF; margin-bottom: 8px; font-size: 1rem;'>🎯 CUSTOMER SEGMENT</h4>
                    <p style='font-weight: 700; font-size: 1.1rem; margin-bottom: 8px; color: #fff;'>{insight['title']}</p>
                    <p style='color: #CCC; font-size: 0.95rem; line-height: 1.4;'>{insight['description']}</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                churn_text = "HIGH CHURN RISK" if churn_result['predicted_class'] == 1 else "LOW CHURN RISK"
                color = "#E50914" if churn_result['predicted_class'] == 1 else "#1DB954"
                icon = "⚠️" if churn_result['predicted_class'] == 1 else "✅"
                st.markdown(f"""
                <div class='success-message' style='border-color: {color};'>
                    <h4 style='color: {color}; margin-bottom: 8px; font-size: 1rem;'>📊 CHURN PREDICTION</h4>
                    <p style='font-weight: 700; font-size: 1.2rem; color: {color}; margin-bottom: 8px;'>{icon} {churn_text}</p>
                    <p style='color: #CCC; font-size: 1rem;'>Probability: <strong style='color: #fff;'>{churn_result['churn_probability']}%</strong></p>
                </div>
                """, unsafe_allow_html=True)

            recommendation = recommend_offer(cluster_label, churn_result['churn_probability'], subscription_type)
            st.markdown(f"""
            <div class='section-card'>
                <h4 style='color: #E50914; margin-bottom: 12px; font-size: 1rem;'>🎁 RECOMMENDED ACTION</h4>
                <p style='font-size: 1rem; font-weight: 500; color: #ddd; line-height: 1.5;'>{recommendation}</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"⚠️ Analysis error: {e}")

# ==========================================
# TAB 2: BATCH ANALYSIS
# ==========================================
with tab2:
    st.markdown("<h3 class='sub-header'>Batch Customer Analysis</h3>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class='section-card'>
        <h4 style='color: #E50914; margin-bottom: 15px; font-size: 1.1rem;'>📁 UPLOAD CUSTOMER DATA</h4>
        <p style='color: #AAA; margin: 0; font-size: 0.95rem;'>Upload a CSV file containing customer data for batch analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"], label_visibility="collapsed")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        st.markdown(f"""
        <div class='success-message'>
            <h4 style='color: #1DB954; margin-bottom: 8px; font-size: 1rem;'>✅ FILE UPLOADED</h4>
            <p style='color: #CCC; margin: 0; font-size: 0.9rem;'><strong>{len(df)}</strong> records • <strong>{len(df.columns)}</strong> columns</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📋 Original Data Preview", expanded=False):
            st.dataframe(df.head(), width="stretch") # Mobile friendly width
        
        cols = ["age", "gender", "subscription_type", "watch_hours", "last_login_days",
                "region", "device", "payment_method", "number_of_profiles",
                "avg_watch_time_per_day", "favorite_genre"]

        def single_row_df(row):
            return pd.DataFrame([row[cols].tolist()], columns=cols)

        with st.spinner('🔄 Processing customer data...'):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text("🔍 Analyzing customer segments...")
            df['segment'] = df.apply(lambda row: assign_cluster(single_row_df(row)), axis=1)
            progress_bar.progress(0.33)
            
            status_text.text("📈 Calculating churn probabilities...")
            df['churn_prob'] = df.apply(lambda row: predict_churn(single_row_df(row))['churn_probability'], axis=1)
            progress_bar.progress(0.66)
            
            status_text.text("🎯 Generating recommendations...")
            df['recommendation'] = df.apply(lambda row: recommend_offer(row['segment'], row['churn_prob'], row['subscription_type']), axis=1)
            progress_bar.progress(1.0)
            status_text.text("✅ Analysis complete!")

        st.session_state.processed_batch_data = df
        
        if 'monthly_revenue' not in df.columns:
            df['monthly_revenue'] = 499
        df['revenue_loss'] = (df['churn_prob'] / 100) * df['monthly_revenue']
        df['churn_prob_after'] = df['churn_prob'] * np.random.uniform(0.6, 0.9, len(df))
    
    if 'processed_batch_data' in st.session_state:
        df = st.session_state.processed_batch_data
        show_batch_results(df)
