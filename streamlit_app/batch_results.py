import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

def show_batch_results(df):
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #000000 0%, #E50914 100%); border-radius: 12px; margin-bottom: 20px;'>
        <h2 style='color: white; margin: 0; font-size: 1.5rem;'>📊 BATCH ANALYSIS RESULTS</h2>
        <p style='color: #FFD700; margin: 8px 0 0 0; font-size: 0.9rem;'>Complete Customer Data with AI Predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    total_customers = len(df)
    high_risk_count = len(df[df['churn_prob'] > 70])
    medium_risk_count = len(df[(df['churn_prob'] >= 30) & (df['churn_prob'] <= 70)])
    avg_churn_prob = df['churn_prob'].mean()
    
    # Changed to 2 columns (stacks to 1 on mobile)
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Customers", total_customers)
        st.metric("High Risk", high_risk_count, delta=f"{high_risk_count/total_customers*100:.1f}%")
    
    with col2:
        st.metric("Medium Risk", medium_risk_count, delta=f"{medium_risk_count/total_customers*100:.1f}%")
        st.metric("Avg Churn Prob", f"{avg_churn_prob:.1f}%")
    
    st.markdown("---")
    st.markdown("#### 👥 Complete Analysis Results")
    
    col1, col2 = st.columns(2)
    with col1:
        risk_filter = st.selectbox("Risk Level", ["All", "High Risk (>70%)", "Medium Risk (30-70%)", "Low Risk (<30%)"], key="risk_filter")
    with col2:
        segment_filter = st.selectbox("Customer Segment", ["All", "Segment 0", "Segment 1", "Segment 2", "Segment 3"], key="segment_filter")
    
    filtered_df = df.copy()
    if risk_filter == "High Risk (>70%)":
        filtered_df = filtered_df[filtered_df['churn_prob'] > 70]
    elif risk_filter == "Medium Risk (30-70%)":
        filtered_df = filtered_df[(filtered_df['churn_prob'] >= 30) & (filtered_df['churn_prob'] <= 70)]
    elif risk_filter == "Low Risk (<30%)":
        filtered_df = filtered_df[filtered_df['churn_prob'] < 30]
    
    if segment_filter != "All":
        segment_num = int(segment_filter.split(" ")[1])
        filtered_df = filtered_df[filtered_df['segment'] == segment_num]
    
    st.markdown(f"**Showing {len(filtered_df)} of {total_customers} customers**")
    
    display_columns = ['age', 'gender', 'subscription_type', 'device', 'watch_hours', 
                       'last_login_days', 'region', 'payment_method', 'number_of_profiles',
                       'avg_watch_time_per_day', 'favorite_genre', 'segment', 'churn_prob', 'recommendation']
    
    available_columns = [col for col in display_columns if col in df.columns]
    display_df = filtered_df[available_columns].copy()
    
    if 'churn_prob' in display_df.columns:
        display_df['churn_prob'] = display_df['churn_prob'].round(1)
    
    def get_risk_level(prob):
        if prob > 70: return "🔴 High"
        elif prob >= 30: return "🟡 Medium"
        else: return "🟢 Low"
    
    if 'churn_prob' in display_df.columns:
        display_df['risk_level'] = display_df['churn_prob'].apply(get_risk_level)
    
    prediction_columns = ['segment', 'risk_level', 'churn_prob', 'recommendation']
    other_columns = [col for col in display_df.columns if col not in prediction_columns]
    final_columns = other_columns + [col for col in prediction_columns if col in display_df.columns]
    display_df = display_df[final_columns]
    
    column_rename_map = {
        'age': 'Age', 'gender': 'Gender', 'subscription_type': 'Subscription',
        'device': 'Device', 'watch_hours': 'Watch Hrs', 'last_login_days': 'Last Login',
        'region': 'Region', 'payment_method': 'Payment', 'number_of_profiles': 'Profiles',
        'avg_watch_time_per_day': 'Avg Watch/Day', 'favorite_genre': 'Genre',
        'segment': 'Segment', 'risk_level': 'Risk', 'churn_prob': 'Churn %', 'recommendation': 'Recommendation'
    }
    display_df = display_df.rename(columns=column_rename_map)
    
    # Mobile-friendly dataframe
    st.dataframe(
        display_df,
        use_container_width=True, # Keeps it responsive
        height=400,
        column_config={
            "Churn %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "Recommendation": st.column_config.TextColumn(width="large")
        }
    )
    
    st.markdown("---")
    st.markdown("#### 📤 Export Results")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(label="📥 Download Filtered", data=filtered_df.to_csv(index=False), file_name="filtered_analysis.csv", mime="text/csv", use_container_width=True)
    with col2:
        st.download_button(label="📥 Download Full", data=df.to_csv(index=False), file_name="complete_analysis.csv", mime="text/csv", use_container_width=True)
