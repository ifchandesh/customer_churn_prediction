# Customer Churn Prediction

This project predicts customer churn using the IBM Telco Customer Churn dataset. It demonstrates how to perform Exploratory Data Analysis (EDA) and apply multiple classification models to identify customers likely to leave.

## Features
- **Exploratory Data Analysis (EDA)**: Analyzes the dataset for missing values and generates visualizations (`churn_distribution.png`, `churn_by_contract.png`) to uncover patterns.
- **Data Preprocessing**: Handles missing data, applies One-Hot Encoding for categorical variables, and scales numerical features using `StandardScaler`.
- **Classification Models**: Compares three models:
  - Logistic Regression
  - Random Forest
  - XGBoost
- **Evaluation Metrics**: Evaluates model performance using Accuracy, Recall, and ROC-AUC scores, presenting a summary comparison.

## Setup Instructions

1. **Create and Activate a Virtual Environment (Recommended)**
   It's best practice to use a virtual environment to manage dependencies.
   
   **Windows:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   
   **macOS/Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install Dependencies**
   Once the virtual environment is active, install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Script**
   Execute the main python script. It will automatically download the dataset if it's not present in the directory.
   ```bash
   python churn_model.py
   ```

## Why Recall and ROC-AUC?
While accuracy is useful, customer churn datasets are often imbalanced (more people stay than leave). 
- **Recall** measures the percentage of actual churners the model successfully identified. High recall is critical to ensure you don't miss at-risk customers.
- **ROC-AUC** measures the model's ability to distinguish between customers who churn and those who stay, across all probability thresholds.
