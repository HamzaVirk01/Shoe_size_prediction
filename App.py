import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open("Assets/model.pkl", "rb") as f:
    model = pickle.load(f)

# Load the label encoder (for gender or categorical features)
with open("Assets/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

st.title("👟 Shoe Size Predictor")

st.write("Enter your details below to predict your shoe size:")

# Input fields (change based on your training features)
height = st.number_input("Height (cm)", min_value=100, max_value=220, step=1)
age = st.number_input("Age", min_value=5, max_value=100, step=1)
gender = st.selectbox("Gender", label_encoder.classes_)

# Convert gender to encoded value
gender_encoded = label_encoder.transform([gender])[0]

# Prepare input array
features = np.array([[height, age, gender_encoded]])

if st.button("Predict Shoe Size"):
    prediction = model.predict(features)
    st.success(f"👟 Predicted Shoe Size: {prediction[0]}")
