# app.py - Streamlit app for Drug Recommendation
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Drug Recommendation System", page_icon="💊", layout="centered")

st.title("💊 Drug Recommendation System")
st.write("Enter patient details to get a recommended drug class (toy demo).")

model = joblib.load("drug_recommender_model.pkl")

with st.form("input_form"):
    age = st.number_input("Age", min_value=1, max_value=120, value=35, step=1)
    sex = st.selectbox("Sex", ["F", "M"])
    bp = st.selectbox("Blood Pressure", ["LOW", "NORMAL", "HIGH"])
    chol = st.selectbox("Cholesterol", ["LOW", "NORMAL", "HIGH"])
    na_k = st.number_input("Na_to_K (Sodium/Potassium ratio)", min_value=0.0, max_value=100.0, value=15.0, step=0.1)
    headache = st.checkbox("Headache", value=False)
    nausea = st.checkbox("Nausea", value=False)
    dizziness = st.checkbox("Dizziness", value=False)
    submitted = st.form_submit_button("Recommend")

if submitted:
    row = pd.DataFrame([{
        "Age": int(age),
        "Sex": sex,
        "BP": bp,
        "Cholesterol": chol,
        "Na_to_K": float(na_k),
        "Headache": int(headache),
        "Nausea": int(nausea),
        "Dizziness": int(dizziness)
    }])
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    labels = model.classes_
    st.success(f"Recommended Drug: **{pred}**")
    st.write("Confidence by class:")
    st.dataframe(pd.DataFrame({"Drug": labels, "Probability": np.round(proba, 3)}).sort_values("Probability", ascending=False).reset_index(drop=True))
    st.caption("Note: This is a synthetic educational demo, not medical advice.")
