import streamlit as st
import pandas as pd
import joblib

st.title("Sugarcane Yield Prediction")

model = joblib.load("models/model.joblib")

district = st.selectbox("District", ["Pune", "Nagpur", "Nashik", "Kolhapur"])
month = st.slider("Month", 1, 12, 7)
rainfall_mm = st.number_input("Rainfall (mm)", value=140.0)
avg_temp_c = st.number_input("Average Temperature (°C)", value=27.0)
humidity_pct = st.number_input("Humidity (%)", value=80.0)
sunshine_hours = st.number_input("Sunshine Hours", value=5.5)
soil_ph = st.number_input("Soil pH", value=6.7)
area_hectares = st.number_input("Area (hectares)", value=2.0)

if st.button("Predict Yield"):
    df = pd.DataFrame([{
        "district": district,
        "month": month,
        "rainfall_mm": rainfall_mm,
        "avg_temp_c": avg_temp_c,
        "humidity_pct": humidity_pct,
        "sunshine_hours": sunshine_hours,
        "soil_ph": soil_ph,
        "area_hectares": area_hectares
    }])

    for dist in ["Nagpur", "Nashik", "Kolhapur"]:
        df[f"district_{dist}"] = (df["district"] == dist).astype(int)
    df = df.drop("district", axis=1)

    prediction = model.predict(df)[0]
    st.success(f"Predicted Sugarcane Yield: {prediction:.2f} tonnes")
    