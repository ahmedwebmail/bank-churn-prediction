import streamlit as st
import pickle
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.tree import plot_tree

# -----------------------------------
# 1. Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Bank Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# 2. Load Trained Model
# ==========================================

def load_model():

    model_path = (
        Path(__file__).parent
        / "bank_churn_decision_tree.pkl"
    )

    return joblib.load(model_path)
model = load_model()

features = [
    "estimated_salary",
    "balance",
    "age",
    "credit_score"
]

# -----------------------------------
# 3. Application title
# -----------------------------------

st.title("🏦 Bank Customer Churn Prediction")

st.write(
    "Predict whether a customer will leave "
    "the bank using a Decision Tree model."
)

st.divider()

# -----------------------------------
# 4. Customer input fields
# -----------------------------------

st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=65000.0,
            step=1000.0
        )

        age = st.slider(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=48
        )

    with col2:

        balance = st.number_input(
            "Bank Balance",
            min_value=0.0,
            value=120000.0,
            step=1000.0
        )

        credit_score = st.slider(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=620
        )

    submit = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# -----------------------------------
# 5. Convert input into DataFrame
# -----------------------------------

input_data = pd.DataFrame({
    "estimated_salary": [estimated_salary],
    "balance": [balance],
    "age": [age],
    "credit_score": [credit_score]
})

# -----------------------------------
# 6. Make prediction
# -----------------------------------

if submit:

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    stayed_prob = probability[0] * 100
    churn_prob = probability[1] * 100

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "The customer is predicted to churn."
        )

    else:

        st.success(
            "The customer is predicted to stay."
        )

    # Display probability metrics
    col1, col2 = st.columns(2)

    col1.metric(
        "Stayed Probability",
        f"{stayed_prob:.2f}%"
    )

    col2.metric(
        "Churn Probability",
        f"{churn_prob:.2f}%"
    )

    # Probability progress bar
    st.write("Estimated Churn Probability")

    st.progress(float(probability[1]))

    # Probability bar chart
    probability_df = pd.DataFrame({
        "Class": ["Stayed", "Churned"],
        "Probability (%)": [
            stayed_prob,
            churn_prob
        ]
    })

    st.bar_chart(
        probability_df,
        x="Class",
        y="Probability (%)"
    )

    st.subheader("Customer Input Data")

    st.dataframe(
        input_data,
        hide_index=True
    )
    
# -----------------------------------
# 12. Sidebar
# -----------------------------------

st.sidebar.title("Project Information")

st.sidebar.write("Algorithm: Decision Tree")
st.sidebar.write("Criterion: Gini Impurity")
st.sidebar.write("Task: Binary Classification")
st.sidebar.write("Dataset: Bank Customer Churn")

st.sidebar.info(
    "This application is developed "
    "for machine learning education "
    "and portfolio demonstration."
)
