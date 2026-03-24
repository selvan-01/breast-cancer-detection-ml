# ============================================================
# 🧠 Breast Cancer Detection - Premium Glass UI
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# -------------------------------
# 🎨 Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Cancer Detection",
    page_icon="🧠",
    layout="wide"
)

# -------------------------------
# 💎 Advanced Glassmorphism CSS
# -------------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Main Glass Card */
.glass-card {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(20px);
    border-radius: 20px;
    padding: 30px;
    margin-top: 20px;
    box-shadow: 0 8px 40px rgba(0,0,0,0.4);
}

/* Title */
.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #ffffff;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #d1d1d1;
    margin-bottom: 20px;
}

/* Button Styling */
.stButton>button {
    background: linear-gradient(45deg, #ff416c, #ff4b2b);
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px #ff4b2b;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(15px);
}

/* Slider */
.stSlider > div > div {
    color: #ff4b2b;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 📂 Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("data.csv")
    data['diagnosis'] = data['diagnosis'].map({'B': 0, 'M': 1})
    return data

dataset = load_data()

# -------------------------------
# 🎯 Data Preparation
# -------------------------------
X = dataset.iloc[:, 2:32].values
y = dataset.iloc[:, 1].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = SVC(gamma='auto', probability=True)
model.fit(X_scaled, y)

# -------------------------------
# 🧠 Header
# -------------------------------
st.markdown("<div class='title'>🧠 Breast Cancer Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered tumor classification system</div>", unsafe_allow_html=True)

# -------------------------------
# 🎛️ Sidebar Inputs
# -------------------------------
st.sidebar.header("🔧 Input Parameters")

def user_input():
    features = []
    for i in range(30):
        val = st.sidebar.slider(
            f"Feature {i+1}",
            float(dataset.iloc[:, 2:32].min().min()),
            float(dataset.iloc[:, 2:32].max().max()),
            float(dataset.iloc[:, 2:32].mean().mean())
        )
        features.append(val)
    return np.array(features).reshape(1, -1)

input_data = user_input()
input_scaled = scaler.transform(input_data)

# -------------------------------
# 💎 Main Glass Card
# -------------------------------
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

st.subheader("🚀 Prediction System")

if st.button("🔍 Analyze Tumor"):

    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Malignant Tumor Detected")
    else:
        st.success("✅ Benign Tumor Detected")

    st.markdown("### 📊 Confidence Score")
    st.write(f"Benign: {prob[0][0]*100:.2f}%")
    st.write(f"Malignant: {prob[0][1]*100:.2f}%")

st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# 📁 Dataset Preview (Glass)
# -------------------------------
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

st.subheader("📁 Dataset Preview")
st.dataframe(dataset.head())

st.markdown("</div>", unsafe_allow_html=True)