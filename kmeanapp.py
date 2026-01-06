import streamlit as st
import pandas as pd
import joblib
import pickle
kmeans = joblib.load("kmeans_models.pkl")
scaler = joblib.load("scaler.joblib")

st.subheader("🔮 Predict New Customer Cluster")

income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    step=1.0
)

score = st.number_input(
    "Spending Score (1-100)",
    min_value=0.0,
    max_value=100.0,
    step=1.0
)

if st.button("Predict Cluster"):
    # Convert input to DataFrame
    new_customer = pd.DataFrame(
        [[income, score]],
        columns=['Annual Income (k$)', 'Spending Score (1-100)']
    )

    # Scale input
    new_customer_scaled = scaler.transform(new_customer)

    # Predict cluster
    cluster = kmeans.predict(new_customer_scaled)[0]

    st.success(f"✅ Customer belongs to Cluster {cluster}")
