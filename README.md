# 📡 Customer Churn Predictor

A machine learning project that predicts whether a telecom/internet subscription customer is likely to cancel their service (churn), built end-to-end from raw data to a deployed, interactive web app.

**🔗 Live demo:** [churn-predictor-libzee.streamlit.app](https://churn-predictor-libzee.streamlit.app)

![Customer Churn Predictor](screenshot.png)
*(Add a screenshot of the app here — save one as `screenshot.png` in the repo root)*

---

## 📋 Overview

Customer churn — when a subscriber cancels their service — is one of the most costly problems for subscription-based businesses. This project builds a model that flags at-risk customers *before* they leave, using account details, subscribed services, and billing information.

The project covers the full data science workflow:
- Exploratory data analysis to understand what drives churn
- Feature engineering and preprocessing
- Model training and evaluation (Logistic Regression vs. Random Forest)
- Coefficient interpretation for business insight
- Deployment as a live, interactive prediction tool

## 📊 Dataset

[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 21 features covering demographics, account information, and subscribed services (phone, internet, streaming, security add-ons, etc.).

## 🔍 Key Findings

Exploratory analysis revealed several strong drivers of churn:

| Factor | Finding |
|---|---|
| **Tenure** | ~62% of customers churn within their first month; churn drops sharply after that |
| **Contract type** | Month-to-month customers churn at 42.7%, vs. only 2.8% for two-year contracts |
| **Internet service** | Fiber optic customers churn at 41.9%, nearly double the rate of DSL customers |
| **Payment method** | Electronic check users churn at 45.3%, roughly 3x the rate of automatic payment methods |
| **Senior citizens** | Churn at 41.7%, compared to 23.6% for non-seniors |

Full analysis with charts and commentary is in [`exploration.ipynb`](exploration.ipynb).

## 🤖 Model Performance

Two models were trained and compared on a stratified 80/20 train/test split, with class weighting to address the ~27% churn base rate:

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 73.9% | 76.0% |
| Churn Precision | 0.51 | 0.53 |
| Churn Recall | 0.78 | 0.78 |
| Churn F1 | 0.61 | 0.63 |

**Logistic Regression was selected for deployment.** Random Forest offered only a marginal improvement, while logistic regression's coefficients provide direct, interpretable insight into *why* a customer is at risk — valuable for a business deciding where to focus retention efforts.

## 🛠️ Tech Stack

- **Python 3.14**
- **pandas / numpy** — data manipulation
- **scikit-learn** — modeling, preprocessing, evaluation
- **matplotlib / seaborn** — visualization
- **Streamlit** — web app and deployment

## 📁 Project Structure

```
churn-prediction/
├── app.py                  # Streamlit web app
├── exploration.ipynb       # Full analysis: EDA, feature engineering, modeling
├── churn_model.pkl         # Trained logistic regression model
├── scaler.pkl              # Fitted StandardScaler for numeric features
├── feature_columns.pkl     # Expected feature order for inference
├── data/                   # Raw dataset
├── requirements.txt        # Python dependencies
└── README.md
```

## 🚀 Running Locally

```bash
# Clone the repo
git clone https://github.com/libzee/churn-prediction.git
cd churn-prediction

# Set up a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## 📈 Possible Next Steps

- Try gradient boosting models (XGBoost/LightGBM) for further comparison
- Add SHAP values for per-prediction explainability
- Incorporate a proper time-windowed churn definition using timestamped usage data
- A/B test retention interventions informed by the model's top features

## 📄 License

This project uses a public dataset released under the [Apache 2.0 License](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) via Kaggle/IBM.
