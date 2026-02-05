
# =========================================================
# AQI AUTOMATION - STREAMLIT DASHBOARD (FULL VERSION)
# =========================================================

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

HAS_EXPLAINABILITY = HAS_SHAP

from pymongo import MongoClient

# ---------------------------------------------------------
# Path & Config
# ---------------------------------------------------------
# Assuming script is in src/app, need to go up two levels for config.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from config import MONGO_URI, DB_NAME

# ---------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="AQI Automation – Hyderabad",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------- 
# Load Data from MongoDB Cloud
# --------------------------------------------------------- 
@st.cache_data(ttl=300)
def load_mongo_data():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client[DB_NAME]
        # Our engineered features are in 'aqi_features' (based on pipeline.py)
        data = list(db.aqi_features.find().sort("timestamp", 1))
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if "_id" in df.columns:
            df.drop(columns="_id", inplace=True)
        
        # Ensure all features exist to prevent prediction errors
        required_cols = [
            "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
            "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
            "hour", "day", "month", "lag1", "lag2", "lag3", "pm2_5"
        ]
        for col in required_cols:
            if col not in df.columns:
                df[col] = 0.0
                
        return df
    except Exception as e:
        st.error(f"❌ Failed to connect to MongoDB: {e}")
        return pd.DataFrame()

df = load_mongo_data()
if df.empty:
    st.error("❌ No data found in MongoDB Feature Store. Run data pipeline first.")
    st.stop()

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.title("🌍 AQI Automation – Hyderabad")

forecast_days = 3
st.sidebar.markdown("**Forecast Horizon:** 3 Days")

pollutants_to_show = st.sidebar.multiselect(
    "Pollutants to Display",
    ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide"],
    default=["pm2_5"]
)

show_shap = st.sidebar.checkbox("Show Explainability", HAS_EXPLAINABILITY)
if show_shap and not HAS_EXPLAINABILITY:
    st.sidebar.warning("Explainability tools (SHAP/Matplotlib) are not installed or are corrupted.")

# ---------------------------------------------------------
# Load Model & Metrics
# ---------------------------------------------------------
# Paths relative to project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models/best_model.pkl")
MODEL_H5_PATH = os.path.join(PROJECT_ROOT, "models/best_model.h5")
METRICS_PATH = os.path.join(PROJECT_ROOT, "models/model_metrics.json")

model = None
if os.path.exists(MODEL_H5_PATH):
    from tensorflow import keras
    model = keras.models.load_model(MODEL_H5_PATH)
elif os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    st.error("❌ Trained model not found. Run training pipeline first (src/models/train.py).")
    st.stop()

metrics = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

best_model_name = max(metrics, key=lambda k: metrics[k]["R2"]) if metrics else "Unknown"

st.sidebar.markdown("### 🏆 Best Model")
st.sidebar.success(best_model_name)

st.sidebar.markdown("### 📊 Model Performance")
for k, v in metrics.items():
    st.sidebar.write(f"**{k}** → RMSE: {v['RMSE']:.2f}, R²: {v['R2']:.2f}")

# ---------------------------------------------------------
# AQI Breakpoints & Category
# ---------------------------------------------------------
AQI_BREAKPOINTS = [
    (0, 50, "Good", "🟢"),
    (51, 100, "Moderate", "🟡"),
    (101, 150, "Unhealthy (Sensitive)", "🟠"),
    (151, 200, "Unhealthy", "🔴"),
    (201, 300, "Very Unhealthy", "🟣"),
    (301, 500, "Hazardous", "⚫"),
]

def aqi_category(pm):
    for low, high, category, emoji in AQI_BREAKPOINTS:
        if low <= pm <= high:
            return category, emoji
    return "Hazardous", "⚫"

def compute_overall_aqi(row):
    # In OpenWeather, main AQI is already computed, but here we can use pm2_5 for metric display
    return row['pm2_5']

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown("""
<div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border-radius: 15px; margin-bottom: 20px;">
    <h1 style="color: white; font-size: 3rem; margin: 0;">🌍 AQI Automation</h1>
    <h2 style="color: #FFD700; font-size: 1.5rem; margin: 10px 0;">Intelligent AQI Forecasting</h2>
    <p style="color: #E0E0E0; font-size: 1.1rem; margin: 10px 0;">Multi-Pollutant • Meteorology • Explainable ML • Forecast Horizon</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Latest Snapshot
# ---------------------------------------------------------
latest = df.iloc[-1]
latest_overall_aqi = latest['aqi'] * 50 # Simplified mapping for scale consistency in UI
overall_category, overall_emoji = aqi_category(latest_overall_aqi)

st.markdown("---")
col1, col2, col3 = st.columns([2,1,1])

with col1:
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white; margin-bottom: 20px;">
        <h1 style="font-size: 4rem; margin: 0; color: white;">{latest_overall_aqi:.0f}</h1>
        <h2 style="font-size: 2rem; margin: 5px 0; color: #FFD700;">Overall AQI</h2>
        <h3 style="font-size: 1.5rem; margin: 5px 0; color: #90EE90;">{overall_category} {overall_emoji}</h3>
        <p style="font-size: 1rem; margin: 10px 0; opacity: 0.9;">Current Air Quality Index</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("### 📊 Pollutants (µg/m³)")
    cols_to_show = ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide"]
    for p in cols_to_show:
        if p in latest:
            st.metric(p.upper(), f"{latest[p]:.1f}")

with col3:
    st.markdown("### 🌡️ Weather Conditions")
    st.metric("Temperature", f"{latest.get('temperature_2m', 0.0):.1f}°C")
    st.metric("Humidity", f"{latest.get('relative_humidity_2m', 0.0):.1f}%")
    st.metric("Wind Speed", f"{latest.get('wind_speed_10m', 0.0):.1f} m/s")
    st.metric("Last Updated", pd.to_datetime(latest.timestamp).strftime("%H:%M"))

# ---------------------------------------------------------
# Forecast Logic
# ---------------------------------------------------------
FEATURE_ORDER = [
    "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
    "hour", "day", "month", "lag1", "lag2", "lag3"
]

current_state = latest.copy()
forecast_values = []
dates = []

for i in range(forecast_days):
    # Select only the features the model was trained on
    input_df = pd.DataFrame([current_state[FEATURE_ORDER]])
    # Remove NaNs if any (GradientBoosting is sensitive)
    input_df = input_df.fillna(0)
    
    # Predict
    pred = model.predict(input_df)[0]
    pred = round(float(pred), 2)
    forecast_values.append(pred)
    dates.append((datetime.now() + timedelta(days=i+1)).strftime("%Y-%m-%d"))

    # Update state for recursive forecast
    current_state["lag3"] = current_state["lag2"]
    current_state["lag2"] = current_state["lag1"]
    current_state["lag1"] = pred

forecast_df = pd.DataFrame({
    "Date": dates,
    "PM2.5": forecast_values
})
forecast_df[["Category","Emoji"]] = forecast_df["PM2.5"].apply(lambda x: pd.Series(aqi_category(x)))

# Alerts
alerts = []
for i, val in enumerate(forecast_values):
    if val > 150:
        alerts.append(f"⚠️ Hazardous AQI predicted for {dates[i]}: {val} µg/m³")

if alerts:
    st.error("🚨 **Hazardous AQI Alerts**")
    for alert in alerts:
        st.error(alert)

# Display Forecast Cards
st.subheader("🔮 3-Day Forecast Breakdown")
cols = st.columns(3)
for i, (_, row) in enumerate(forecast_df.iterrows()):
    with cols[i]:
        st.markdown(f"""
        <div style="padding: 15px; background: rgba(255, 255, 255, 0.05); border-radius: 10px; border-left: 5px solid {'#00E400' if row['PM2.5'] <= 50 else '#FFFF00' if row['PM2.5'] <= 100 else '#FF7E00' if row['PM2.5'] <= 150 else '#FF0000'};">
            <h4 style="margin: 0;">{row.Date}</h4>
            <h2 style="margin: 5px 0;">{row['PM2.5']} <small style="font-size: 0.8rem;">µg/m³</small></h2>
            <p style="margin: 0; font-weight: bold;">{row.Emoji} {row.Category}</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Trend Chart (Enhanced)
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📈 Detailed AQI Trend & Forecast")
fig = go.Figure()

# Background Shading for AQI Categories
fig.add_hrect(y0=0, y1=50, fillcolor="green", opacity=0.1, line_width=0, annotation_text="Good", annotation_position="inside right")
fig.add_hrect(y0=51, y1=100, fillcolor="yellow", opacity=0.1, line_width=0, annotation_text="Moderate", annotation_position="inside right")
fig.add_hrect(y0=101, y1=150, fillcolor="orange", opacity=0.1, line_width=0, annotation_text="Unhealthy for Sensitive", annotation_position="inside right")
fig.add_hrect(y0=151, y1=500, fillcolor="red", opacity=0.1, line_width=0, annotation_text="Unhealthy", annotation_position="inside right")

# Observed
obs_x = pd.to_datetime(df.tail(24)['timestamp'])
obs_y = df.tail(24)["pm2_5"]

fig.add_trace(go.Scatter(
    x=obs_x,
    y=obs_y,
    mode="lines+markers",
    name="Historical (Observed)",
    line=dict(color="#1f77b4", width=3),
    fill='tozeroy'
))

# Forecast (starting from the last observed point for continuity)
forecast_x = [obs_x.iloc[-1]] + [pd.to_datetime(d) for d in forecast_df["Date"]]
forecast_y = [obs_y.iloc[-1]] + forecast_df["PM2.5"].tolist()

fig.add_trace(go.Scatter(
    x=forecast_x,
    y=forecast_y,
    mode="lines+markers",
    name="AI Prediction",
    line=dict(color="#d62728", width=4, dash="dash"),
    marker=dict(size=10, symbol="star")
))

fig.update_layout(
    xaxis_title="Timeline", 
    yaxis_title="PM2.5 Concentration (µg/m³)",
    template="plotly_white",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig, use_container_width=True)

# Forecast Insights Section
with st.expander("🔍 AI Forecast Insights & Health Advice", expanded=True):
    st.markdown("### Why this matters?")
    info_cols = st.columns(3)
    for i, (_, row) in enumerate(forecast_df.iterrows()):
        with info_cols[i]:
            st.markdown(f"**{row.Date} Insights:**")
            if row['PM2.5'] <= 50:
                st.write("✅ Air is clean. Perfect day for outdoor activities and exercise.")
            elif row['PM2.5'] <= 100:
                st.write("🟡 Acceptable air quality. Extremely sensitive individuals should limit prolonged outdoor exertion.")
            elif row['PM2.5'] <= 150:
                st.write("🟠 Sensitive groups (children, elderly, asthma patients) should reduce heavy outdoor work.")
            else:
                st.write("🚨 Hazardous breathing conditions. Everyone should limit outdoor time and use N95 masks.")
    
    st.info("💡 **AI Analysis:** These predictions are based on humidity, temperature, and recent pollution lags. High wind speeds typically lower these numbers, while high humidity can trap pollutants closer to the ground.")

# ---------------------------------------------------------
# SHAP Explainability
# ---------------------------------------------------------
if show_shap:
    st.subheader("🧠 Feature Importance (SHAP)")
    if HAS_SHAP:
        try:
            X = df[FEATURE_ORDER].tail(100)
            explainer = shap.Explainer(model, X)
            shap_values = explainer(X)
            
            if HAS_MATPLOTLIB:
                # Standard SHAP plot
                fig_shap, ax = plt.subplots()
                shap.summary_plot(shap_values, X, plot_type="bar", show=False)
                plt.tight_layout()
                st.pyplot(fig_shap)
            else:
                # Plotly Fallback (No matplotlib required)
                importance = np.abs(shap_values.values).mean(axis=0)
                imp_df = pd.DataFrame({
                    "Feature": FEATURE_ORDER,
                    "Impact": importance
                }).sort_values("Impact", ascending=True)
                
                fig_plotly = px.bar(
                    imp_df, 
                    x="Impact", 
                    y="Feature", 
                    orientation='h',
                    title="Feature Importance (Plotly Fallback)",
                    color="Impact",
                    color_continuous_scale="Viridis"
                )
                st.plotly_chart(fig_plotly, use_container_width=True)
                pass

                
        except Exception as e:
            st.warning(f"SHAP explanation failed: {e}")
    else:
         st.error("Explainability features (SHAP) are not installed. Please run 'pip install shap'.")

# Footer
st.markdown("---")
st.markdown("Developed by **Laraib Liaquat** | AQI Automation – Multi-Pollutant • CI/CD • Explainable ML")
