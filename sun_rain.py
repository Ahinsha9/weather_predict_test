# streamlit_weather_app.py
import streamlit as st
import pandas as pd
import joblib

# Load saved model and scaler
model = joblib.load("weather_model(1).pkl")
scaler = joblib.load("weather_scaler(1).pkl")

st.title("🌤️ Sun vs. Rain Weather Predictor")

st.write("Enter weather details below to predict if the day will be **Sunny** or **Rainy**.")

# Input fields
precipitation = st.number_input("Precipitation (mm)", min_value=0.0, step=0.1)
temp_max = st.number_input("Max Temperature (°C)", step=0.1)
temp_min = st.number_input("Min Temperature (°C)", step=0.1)
wind = st.number_input("Wind Speed (m/s)", step=0.1)

if st.button("Predict Weather"):
    # Prepare input
    input_df = pd.DataFrame(
        [[precipitation, temp_max, temp_min, wind]],
        columns=["precipitation", "temp_max", "temp_min", "wind"]
    )

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    label = "☀️ Sunny" if prediction == 1 else "🌧️ Rainy"

    st.subheader(f"Prediction: {label}")
