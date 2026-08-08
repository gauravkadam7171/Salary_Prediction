import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💰",
    layout="centered"
)

# -----------------------------
# Load Trained Model
# -----------------------------
try:
    model = joblib.load("salary_prediction_model.pkl")
except FileNotFoundError:
    st.error("❌ salary_prediction_model.pkl file not found!")
    st.stop()

# -----------------------------
# Title
# -----------------------------
st.title("💰 Employee Salary Prediction")
st.write("Predict employee salary using Age and Experience.")

st.divider()

# -----------------------------
# User Input
# -----------------------------
age = st.number_input(
    "Enter Age",
    min_value=18,
    max_value=70,
    value=25,
    step=1
)

experience = st.number_input(
    "Enter Experience (Years)",
    min_value=0.0,
    max_value=50.0,
    value=2.0,
    step=0.5
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Salary"):

    # Create input DataFrame
    new_employee = pd.DataFrame({
        "Age": [age],
        "Experience": [experience]
    })

    # Match exact feature order used during model training
    try:
        new_employee = new_employee[model.feature_names_in_]
    except AttributeError:
        st.error("❌ Model does not contain feature names.")
        st.stop()

    # Make prediction
    prediction = model.predict(new_employee)

    # Convert NumPy value to normal Python number
    salary = float(prediction[0])

    # Display result
    st.success(
        f"💰 Predicted Salary: ₹{salary:,.2f}"
    )

    # Show entered details
    st.subheader("Employee Details")

    result = pd.DataFrame({
        "Age": [age],
        "Experience": [experience],
        "Predicted Salary": [salary]
    })

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )