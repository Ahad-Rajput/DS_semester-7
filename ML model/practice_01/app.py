import streamlit as st
import joblib

mdl = joblib.load("linear_mdl.pkl")

st.header("Car Selling Price Prediction")

years = st.number_input("Which year did you buy it?",
                        min_value=2000,
                        max_value=2026,
                        step=1)

km_driven = st.number_input("How many KM the car has driven?",
                            min_value=1000)

if st.button("Predict"):
    features = [[years, km_driven]]
    prediction = mdl.predict(features)
    st.success(f"**Predicted Selling Price:** {prediction[0]:,.2f}")