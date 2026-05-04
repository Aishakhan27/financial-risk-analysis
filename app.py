from matplotlib import _preprocess_data
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.predict import predict
from src.preprocess import load_data, clean_data, feature_engineering, create_target
from src.preprocess import preprocess_pipeline
st.set_page_config(page_title="💰 Finance AI", layout="wide")

# Custom CSS
st.markdown("""
<style>
body {
    background-color: #0f172a;
    color: white;
}
.stApp {
    background: linear-gradient(135deg, #1e293b, #0f172a);
}
h1 {
    color: #38bdf8;
    text-align: center;
}
.stButton>button {
    background-color: #38bdf8;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="Financial Risk Dashboard", layout="wide")

st.title("💰 Financial Risk Analysis Dashboard")
df = load_data()
df = clean_data(df)
df = feature_engineering(df)
df = create_target(df)
st.sidebar.header("User Input")

col1, col2 = st.columns(2)

with col1:
    income = st.number_input("💵 Monthly Income", min_value=0.0, step=1000.0)
    expenses = st.number_input("💸 Monthly Expenses", min_value=0.0, step=1000.0)
    savings = st.number_input("💰 Savings", min_value=0.0, step=1000.0)

with col2:
    emi = st.number_input("🏦 EMI", min_value=0.0, step=500.0)
    loan_amount = st.number_input("💳 Loan Amount", min_value=0.0, step=1000.0)
    credit_score = st.number_input("📊 Credit Score", min_value=300, max_value=900, step=10)

# Prediction
if st.sidebar.button("Predict Risk"):
    data = {
        "monthly_income_usd": income,
        "monthly_expenses_usd": expenses,
        "savings_usd": savings,
        "monthly_emi_usd": emi,
        "credit_score": credit_score,
        "loan_amount_usd": loan_amount
    }

    result = predict(data)

    if result == 0:
        st.success("🟢 Low Risk")
    elif result == 1:
        st.warning("🟡 Medium Risk")
    else:
        st.error("🔴 High Risk")

st.divider()

# 📊 Charts

col1, col2 = st.columns(2)

# Risk Distribution
with col1:
    st.subheader("Risk Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='risk', data=df, ax=ax)
    st.pyplot(fig)

# Credit Score vs Risk
with col2:
    st.subheader("Credit Score vs Risk")
    fig, ax = plt.subplots()
    sns.boxplot(x='risk', y='credit_score', data=df, ax=ax)
    st.pyplot(fig)

# Income vs Expenses
st.subheader("Income vs Expenses")
fig, ax = plt.subplots()
ax.scatter(df['monthly_income_usd'], df['monthly_expenses_usd'])
st.pyplot(fig)

# Correlation Heatmap
st.subheader("Feature Correlation")
fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', ax=ax)
st.pyplot(fig)