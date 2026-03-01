import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Wine Quality App", layout="wide")

# -------------------- HEADER IMAGE --------------------
st.image("https://images.unsplash.com/photo-1510812431401-41d2bd2722f3", use_container_width=True)

st.markdown("<h1 style='text-align: center; color: #800000;'>🍷 Wine Quality Classification App</h1>", unsafe_allow_html=True)
st.write("This app predicts whether a wine is **High Quality** or **Low Quality** using Machine Learning.")

st.divider()

# -------------------- SIDEBAR --------------------
st.sidebar.title("📌 Project Information")
st.sidebar.info("""
**Wine Quality Classification**

- Model: Random Forest
- Dataset Size: 6497 samples
- Features: 11 chemical properties
- Test Accuracy: ~89%
- Cross Validation: ~82%
""")

# -------------------- LOAD DATA --------------------
df = pd.read_csv("wine-quality-white-and-red.csv")

df['type'] = df['type'].map({'white':0, 'red':1})
df['quality'] = df['quality'].apply(lambda x: 1 if x >= 7 else 0)

X = df.drop("quality", axis=1)
y = df["quality"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=500, random_state=42)
model.fit(X_scaled, y)

# -------------------- DATASET VISUALIZATION --------------------
st.subheader("📊 Wine Quality Distribution")

quality_counts = df['quality'].value_counts()

fig1, ax1 = plt.subplots()
ax1.bar(["Low Quality", "High Quality"], quality_counts)
ax1.set_ylabel("Count")
ax1.set_title("Wine Quality Distribution")

st.pyplot(fig1)

st.divider()

# -------------------- INPUT SECTION --------------------
st.subheader("🧪 Enter Wine Chemical Properties")

col1, col2, col3 = st.columns(3)

with col1:
    wine_type = st.selectbox("Wine Type", ["White", "Red"])
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.0)
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.3)
    citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.3)

with col2:
    residual_sugar = st.number_input("Residual Sugar", 0.0, 30.0, 5.0)
    chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.05)
    free_sulfur = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 30.0)

with col3:
    total_sulfur = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 120.0)
    density = st.number_input("Density", 0.9900, 1.0100, 0.9950)
    pH = st.number_input("pH", 0.0, 14.0, 3.2)
    sulphates = st.number_input("Sulphates", 0.0, 2.0, 0.5)
    alcohol = st.number_input("Alcohol", 0.0, 20.0, 10.0)

st.divider()

# -------------------- PREDICTION --------------------
if st.button("🔍 Predict Quality", use_container_width=True):
    
    type_encoded = 0 if wine_type == "White" else 1
    
    input_data = np.array([[type_encoded,
                            fixed_acidity,
                            volatile_acidity,
                            citric_acid,
                            residual_sugar,
                            chlorides,
                            free_sulfur,
                            total_sulfur,
                            density,
                            pH,
                            sulphates,
                            alcohol]])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    
    st.subheader("📊 Prediction Result")
    
    if prediction[0] == 1:
        st.success("🎉 This is a HIGH QUALITY Wine!")
    else:
        st.error("⚠ This is a LOW QUALITY Wine.")

st.divider()

# -------------------- FEATURE IMPORTANCE --------------------
st.subheader("📈 Feature Importance (Random Forest)")

importance = model.feature_importances_
features = X.columns

fig2, ax2 = plt.subplots(figsize=(8,6))
ax2.barh(features, importance)
ax2.set_xlabel("Importance Score")
ax2.set_title("Feature Importance")

st.pyplot(fig2)