# 📊 Telecom Customer Churn Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ifchandesh/customer_churn_prediction/blob/main/customer_churn.ipynb)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/ifchandesh/customer_churn_prediction)

An end-to-end Machine Learning and Business Intelligence solution for predicting customer churn on the **IBM Telco Customer Churn dataset**, designed to run interactively in **Google Colab** without any local environment setup.

---

## 🚀 Quickstart: Run in Google Colab

Click the badge below to open the complete interactive notebook in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ifchandesh/customer_churn_prediction/blob/main/customer_churn.ipynb)

> **In Colab:** Go to `Runtime` ➔ `Run all` (or press `Ctrl + F9`). The notebook automatically installs all dependencies, fetches the dataset, performs EDA, trains the 3 classification models, plots performance graphs, and outputs actionable retention insights.

---

## 🌟 Key Features

1. **Zero-Setup Google Colab Execution**:
   - Runs directly in Google Colab with 1-click cloud execution.
2. **Exploratory Data Analysis (EDA) Graphics**:
   - Clean, focused charts analyzing Churn Distribution, Tenure Lifespan, Contract Types, Internet Services, Monthly Charges, and Payment Methods.
3. **Streamlined Preprocessing**:
   - Handles missing values, performs One-Hot Encoding for categorical features, scales numerical inputs, and uses a stratified 80/20 train/test split.
4. **Classification Models (Imbalance-Aware)**:
   - Trains and compares **Logistic Regression**, **Random Forest**, and **XGBoost** with class balancing (`class_weight='balanced'` and `scale_pos_weight`) to boost churn detection (Recall) to **>75%**.
5. **Standardized Evaluation Metrics**:
   - Evaluates performance strictly on **Accuracy**, **Recall**, and **ROC-AUC**, plus a full confusion matrix breakdown (True Positives vs False Negatives).
6. **Feature Importance & Business Insights**:
   - Identifies top churn drivers and provides actionable retention recommendations.
7. **Model Persistence & Export**:
   - Serializes the best trained model and scaler to `.joblib` artifacts with an integrated Colab download helper for instant production deployment.

---

## 📁 Repository Structure

```text
customer_churn_prediction/
├── customer_churn.ipynb  # 🚀 Main Google Colab Notebook (with outputs)
├── LICENSE               # MIT License
├── .gitignore
└── README.md
```

---

## 📊 Core Business Findings

| Observation | Business Impact | Recommended Strategy |
| :--- | :--- | :--- |
| **Early Attrition** | Churn is heaviest in months 0–12 | Prioritize 90-day customer onboarding & check-ins. |
| **Month-to-Month Contracts** | >40% churn rate vs <3% on 2-year contracts | Offer incentives/discounts for annual contract upgrades. |
| **Fiber Optic Attrition** | Fiber users churn disproportionately vs DSL | Audit fiber pricing competitiveness and network reliability. |
| **Electronic Check Payment** | ~45% churn rate | Provide recurring billing discounts to switch to Auto-Pay. |
| **Tech Support Impact** | Lack of Tech Support strongly increases churn | Bundle Tech Support into premium broadband tiers. |

---

## 📄 License
This project is open source and available under the [MIT License](LICENSE).
