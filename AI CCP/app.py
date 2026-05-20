import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json
import os

# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="Climate Intelligence Hub",
    page_icon="⛈️",
    layout="wide"
)

# =========================================
# ASSET LOADING (MODELS, SCALERS, METRICS)
# =========================================
@st.cache_resource
def load_ml_assets():
    # Load Pre-processors
    scaler = joblib.load('streamlit_assets/models/scaler.joblib')
    le = joblib.load('streamlit_assets/models/label_encoder.joblib')
    
    # Load Feature Names to ensure correct column order
    with open('streamlit_assets/models/feature_names.json', 'r') as f:
        feature_names = json.load(f)
        
    # Load Metrics
    with open('streamlit_assets/model_metrics.json', 'r') as f:
        metrics = json.load(f)
        
    return scaler, le, feature_names, metrics

scaler, le, feature_names, model_metrics = load_ml_assets()

# Helper to load specific model based on selection
def load_selected_model(model_display_name):
    # Mapping display name to saved filename
    model_map = {
        "Logistic Regression": "logistic_regression.joblib",
        "Random Forest": "random_forest.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Linear SVM (SGD)": "linear_svm_sgd.joblib",
        "KNN": "knn.joblib",
        "Hist Gradient Boosting": "hist_gradient_boosting.joblib",
        "AdaBoost": "adaboost.joblib",
        "Extra Trees": "extra_trees.joblib",
        "Naive Bayes": "naive_bayes.joblib",
        "XGBoost": "xgboost.joblib"
    }
    filename = model_map.get(model_display_name)
    return joblib.load(f'streamlit_assets/models/{filename}')
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_lac_data.csv")
    
    # Rename for consistency with your notebook renaming
    df = df.rename(columns={
        "Locations": "Location",
        "Temp_Avg_2m": "Temperature",
        "Corrected_Precipitation": "Precipitation",
        "Relative_Humidity": "Humidity",
        "WindSpeed_2m_Max": "Max_Wind",
        "UV_Index": "UV_Index"
    })
    
    # Pre-calculate yearly averages for the trends
    # This mimics your 'yearly_data' variable in the notebook
    yearly_df = df.groupby(["Location", "YEAR"]).mean(numeric_only=True).reset_index()
    
    return df, yearly_df

df, yearly_df = load_data()
# =========================================
# CUSTOM STYLING (Kept from your original)
# =========================================
st.markdown("""
<style>
/* ===== ROOT COLORS ===== */
:root {
    --bg-main: #0B1220;
    --bg-glass: rgba(30, 58, 138, 0.18);
    --border-glass: rgba(147, 197, 253, 0.25);
    --blue-soft: #93C5FD;
    --blue-main: #2563EB;
    --blue-deep: #1E40AF;
    --text-main: #E6F1FF;
}

/* ===== GLOBAL ===== */
html, body, [class*="css"] {
    background-color: var(--bg-main);
    color: var(--text-main);
    font-family: 'Inter', sans-serif;
}

.main {
    background-color: var(--bg-main);
}

/* ===== GLASS EFFECT (Reusable) ===== */
.glass {
    background: var(--bg-glass);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border-glass);
    border-radius: 18px;
}

/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #020617);
    border-right: 1px solid var(--border-glass);
}

/* Sidebar titles */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: var(--blue-soft);
}

/* Sidebar text */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: var(--text-main);
}

/* ===== METRIC CARDS (GLASS) ===== */
div[data-testid="stMetric"] {
    background: var(--bg-glass);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-radius: 18px;
    border: 1px solid var(--border-glass);
    box-shadow: 0 8px 32px rgba(30, 64, 175, 0.35);
    padding: 20px;
    text-align: center;
}

/* Metric label */
div[data-testid="stMetric"] label {
    color: var(--blue-soft) !important;
    font-weight: 700;
}

/* Metric value */
div[data-testid="stMetric"] div {
    color: #FFFFFF !important;
    font-weight: 800;
    font-size: 1.9rem;
}

/* ===== INPUTS & SELECTBOXES ===== */
input, select, textarea {
    background: rgba(2, 6, 23, 0.6) !important;
    color: var(--text-main) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(10px);
}

/* Focus state */
input:focus, select:focus, textarea:focus {
    outline: none !important;
    border-color: var(--blue-main) !important;
    box-shadow: 0 0 0 1px var(--blue-main);
}

/* ===== BUTTONS ===== */
.stButton > button {
    background: linear-gradient(90deg, var(--blue-deep), var(--blue-main));
    color: #FFFFFF;
    border-radius: 14px;
    font-weight: 700;
    width: 100%;
    border: none;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.5);
}

/* Button hover */
.stButton > button:hover {
    box-shadow: 0 10px 30px rgba(37, 99, 235, 0.8);
}

/* ===== DIVIDERS ===== */
hr {
    border-color: var(--border-glass);
}

/* ===== TABS ===== */
button[data-baseweb="tab"] {
    background: rgba(30, 58, 138, 0.25);
    color: var(--text-main);
    border-radius: 12px;
    margin-right: 6px;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, var(--blue-deep), var(--blue-main));
    color: #FFFFFF;
}

/* ===== DATAFRAME ===== */
[data-testid="stDataFrame"] {
    background: var(--bg-glass);
    backdrop-filter: blur(14px);
    border-radius: 18px;
    border: 1px solid var(--border-glass);
}
</style>
""", unsafe_allow_html=True)

# =========================================
# SIDEBAR
# =========================================
with st.sidebar:
    st.markdown("## ⛈️ Model Selection")
    # User chooses the model saved from Colab
    selected_model_name = st.selectbox(
        "Choose ML Model",
        [m['Model'] for m in model_metrics]
    )
    
    st.divider()
    
    # Show performance of selected model
    current_metrics = next(item for item in model_metrics if item["Model"] == selected_model_name)
    st.metric("Model Accuracy", f"{current_metrics['Accuracy']*100:.2f}%")
    st.metric("Model Precision", f"{current_metrics['Precision']:.2f}")

    st.divider()
    st.caption("Developed by Muhammad Talal Siddiqui")

# =========================================
# MAIN CONTENT
# =========================================
st.markdown("<h1 style='text-align: center;'>Climate Intelligence Hub</h1>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Analytics", "🤖 Predict Rain", "📈 Model Comparison"])

# =========================================
# TAB 1 – ANALYTICS (Using saved PNGs)
# =========================================
with tab1:
    st.subheader("📈 Long-term Climate Trends")
    st.info("These charts show the yearly average values per location.")

    # Dropdown to select which trend to view
    trend_option = st.selectbox(
        "Select Trend Metric",
        ["Temperature", "Precipitation", "Humidity", "Max_Wind", "UV_Index"]
    )

    # Dictionary for Y-axis labels
    labels = {
        "Temperature": "Average Temperature (°C)",
        "Precipitation": "Annual Precipitation (mm)",
        "Humidity": "Relative Humidity (%)",
        "Max_Wind": "Max Wind Speed (m/s)",
        "UV_Index": "UV Index Level"
    }

    # Create the Interactive Trend Chart (Plotly)
    fig_trend = px.line(
        yearly_df, 
        x="YEAR", 
        y=trend_option, 
        color="Location",
        markers=True,
        title=f"Yearly {trend_option} Trend by Location",
        labels={trend_option: labels[trend_option], "YEAR": "Year"},
        template="plotly_dark" # Matches your dark theme
    )

    # Customize the look to match your styling
    fig_trend.update_layout(
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    
    st.plotly_chart(fig_trend, use_container_width=True)

    st.divider()

    # --- Small Multiples / Comparative Analysis ---
    st.subheader("📍 Location-Wise Breakdown")
    col1, col2 = st.columns(2)

    with col1:
        # Distribution of the selected metric
        fig_box = px.box(
            df, 
            x="Location", 
            y=trend_option, 
            color="Location",
            title=f"{trend_option} Distribution Range",
            template="plotly_dark"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        # Comparison of current location vs others
        avg_val = yearly_df.groupby("Location")[trend_option].mean().reset_index()
        fig_bar = px.bar(
            avg_val, 
            x="Location", 
            y=trend_option,
            title=f"Historical Average {trend_option} per Location",
            color=trend_option,
            color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# =========================================
# TAB 2 – PREDICTION (18 Feature Input)
# =========================================
with tab2:
    st.subheader(f"Rainfall Prediction using {selected_model_name}")
    
    # Use columns to organize the 18 required features
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        
        with c1:
            year = st.number_input("Year", value=2025)
            doy = st.slider("Day of Year (DOY)", 1, 365, 180)
            uv = st.slider("UV Index", 0.0, 15.0, 5.0)
            solar = st.number_input("Solar Radiation DNI", value=15.0)
            temp_avg = st.slider("Avg Temp (°C)", -10.0, 50.0, 25.0)
            dew = st.slider("Dew Point", -10.0, 30.0, 15.0)

        with c2:
            t_range = st.number_input("Temp Range", value=10.0)
            t_max = st.number_input("Temp Max", value=30.0)
            t_min = st.number_input("Temp Min", value=20.0)
            spec_hum = st.number_input("Specific Humidity", value=12.0)
            rel_hum = st.slider("Relative Humidity (%)", 0.0, 100.0, 50.0)
            pressure = st.number_input("Surface Pressure (kPa)", value=101.0)

        with c3:
            w_max = st.number_input("Wind Speed 2m Max", value=5.0)
            w_min = st.number_input("Wind Speed 2m Min", value=1.0)
            w_range = st.number_input("Wind Speed Range", value=4.0)
            w_dir = st.slider("Wind Direction (°)", 0, 360, 180)
            w10_min = st.number_input("Wind Speed 10m Min", value=2.0)
            wet_bulb = st.number_input("Wet Bulb Temp", value=20.0)

        predict_btn = st.form_submit_button("Run Prediction")

    if predict_btn:
        # 1. Arrange data in the exact order of 'feature_names'
        input_data = pd.DataFrame([[
            year, doy, uv, solar, temp_avg, dew, t_range, t_max, t_min,
            spec_hum, rel_hum, pressure, w_max, w_min, w_range, w_dir, 
            w10_min, wet_bulb
        ]], columns=feature_names)

        # 2. Scale
        input_scaled = scaler.transform(input_data)

        # 3. Load model and predict
        model = load_selected_model(selected_model_name)
        prediction = model.predict(input_scaled)[0]
        
        # Some models (like SVM) might not support predict_proba without extra config
        try:
            prob = model.predict_proba(input_scaled)[0][1] * 100
            prob_text = f"Probability: {prob:.1f}%"
        except:
            prob_text = "Probability: N/A (Model type does not support probability)"

        st.divider()
        if prediction == 1:
            st.error(f"### 🌧️ Rain Expected\n{prob_text}")
        else:
            st.success(f"### ☀️ No Rain Expected\n{prob_text}")

# =========================================
# TAB 3 – MODEL PERFORMANCE
# =========================================
with tab3:
    st.subheader("Model Comparison Metrics")
    
    # Display the metrics JSON as a table
    df_metrics = (
        pd.DataFrame(model_metrics)
        .sort_values(by="Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    st.dataframe(df_metrics, use_container_width=True)

    # Display the comparison bar chart saved from Colab
    st.image("streamlit_assets/plots/model_comparison.png", use_container_width=True)