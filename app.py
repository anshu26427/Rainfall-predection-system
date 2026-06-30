#  Local URL: http://localhost:8501
#  Network URL: http://172.16.104.251:8501
# python -m streamlit run app.py


import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Rainfall Prediction System",
    page_icon="🌧️",
    layout="centered"
)

st.title("🌧️ Rainfall Prediction System")
st.write("Enter weather parameters to predict rainfall.")

with open("rainfall_prediction_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]

pressure = st.number_input("Pressure", value=1015.9)
dewpoint = st.number_input("Dew Point", value=19.9)
humidity = st.slider("Humidity", 0, 100, 95)
cloud = st.slider("Cloud", 0, 100, 81)
sunshine = st.number_input("Sunshine", value=0.0)
winddirection = st.number_input("Wind Direction", value=40.0)
windspeed = st.number_input("Wind Speed", value=13.7)

if st.button("Predict"):

    input_df = pd.DataFrame([[
        pressure,
        dewpoint,
        humidity,
        cloud,
        sunshine,
        winddirection,
        windspeed
    ]],
    columns=model_data["feature_names"])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    if prediction == 1:
        st.success("🌧️ Rainfall Expected")
        st.write(f"Confidence: {probability[1]*100:.2f}%")
    else:
        st.info("☀️ No Rainfall Expected")
        st.write(f"Confidence: {probability[0]*100:.2f}%")