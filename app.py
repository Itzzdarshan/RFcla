import streamlit as st
import pickle
import numpy as np
import time

st.set_page_config(page_title="NASA Exoplanet Hunter", page_icon="🌌", layout="wide")

# CSS: Glassmorphism + Deep Space Nebula Background
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(rgba(0,0,0,0.7), rgba(0,0,0,0.7)), 
                    url("https://images.unsplash.com/photo-1464802686167-b939a6910659?q=80&w=2070");
        background-size: cover;
        color: #E0E0E0;
    }
    .header-text {
        font-family: 'Courier New', Courier, monospace;
        color: #00D4FF;
        text-align: center;
        text-shadow: 0 0 10px #00D4FF;
        font-size: 50px;
    }
    div[data-testid="stMetricValue"] { color: #00D4FF !important; }
    </style>
    """, unsafe_allow_html=True)

# LOAD MODEL
with open('exoplanet_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.markdown("<h1 class='header-text'>🛰️ NASA EXOPLANET HUNTER</h1>", unsafe_allow_html=True)
st.write("<p style='text-align: center;'>Classifying distant signals using Random Forest Intelligence</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📡 Star Light Signal")
    flux = st.slider("Flux Variation (Light Dip Intensity)", 10.0, 500.0, 150.0)
    period = st.slider("Orbital Period (Days)", 0.5, 500.0, 45.0)

with col2:
    st.subheader("🌞 Star Properties")
    radius = st.slider("Estimated Planet Radius (Earth Units)", 0.5, 20.0, 1.5)
    temp = st.slider("Host Star Temp (Kelvin)", 3000, 10000, 5800)

if st.button("🚀 ANALYZE SIGNAL"):
    with st.spinner("🔭 Scanning Deep Space Sectors..."):
        time.sleep(1.5)
        features = np.array([[flux, period, radius, temp]])
        prediction = model.predict(features)[0]
        
    if prediction == "Exoplanet":
        st.success("✨ POSITIVE IDENTIFICATION: A new world has been discovered!")
    else:
        st.error("☄️ CLASSIFIED AS FALSE POSITIVE: Data points to an anomaly or stellar flare.")