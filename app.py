import streamlit as st
import pandas as pd
import joblib

# ============================================
# Load saved model, scaler, and feature columns
# ============================================
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📡", layout="wide")

# ============================================
# Custom styling
# ============================================
st.markdown("""
    <style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #6b7280;
        font-size: 1.05rem;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }
    .info-box {
        background-color: #f0f4ff;
        border-left: 4px solid #4f6df5;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #374151;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# Header
# ============================================
st.markdown('<p class="main-title">📡 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">A machine learning tool for predicting telecom subscriber churn</p>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
This tool predicts whether a <b>telecom / internet subscription customer</b> is likely to 
<b>cancel their service (churn)</b>, based on their account details, subscribed services, and billing information. 
It was trained on the <a href="https://www.kaggle.com/datasets/blastchar/telco-customer-churn" target="_blank">
IBM Telco Customer Churn dataset</a> using logistic regression, achieving 78% recall on identifying customers 
at risk of leaving.
<br><br>
Fill in the customer's details below and click <b>Predict Churn Risk</b> to see the model's assessment.
</div>
""", unsafe_allow_html=True)

st.divider()

# ============================================
# Inputs
# ============================================
st.markdown('<p class="section-header">Customer Details</p>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

with col2:
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)

total_charges = monthly_charges * tenure  # simple estimate

# ============================================
# Predict button and result
# ============================================
if st.button("Predict Churn Risk", type="primary"):
    input_dict = {
        'gender': gender,
        'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
    }

    input_df = pd.DataFrame([input_dict])

    # One-hot encode the same way as training
    input_encoded = pd.get_dummies(input_df)

    # Ensure all expected columns exist, fill missing ones with 0
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Scale the numeric columns
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_encoded[numeric_cols] = scaler.transform(input_encoded[numeric_cols])

    # Predict
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ **High Churn Risk ({probability:.1%})**")
    else:
        st.success(f"✅ **Low Churn Risk ({probability:.1%})**")

    st.caption("This prediction is based on a logistic regression model trained on historical telecom "
               "customer data. It should be used as a decision-support signal, not a definitive outcome.")