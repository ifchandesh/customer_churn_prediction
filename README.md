# Customer Churn Prediction

This project predicts customer churn using the IBM Telco Customer Churn dataset. It demonstrates how to perform Exploratory Data Analysis (EDA) and apply multiple classification models to identify customers likely to leave.

## Features
- **Exploratory Data Analysis (EDA)**: Cleans the data and generates comprehensive visualizations into the `images/` directory. For full findings, refer to [RESULT.md](RESULT.md).
- **Data Preprocessing**: Handles missing values, applies One-Hot Encoding to categorical variables, and scales numerical features using `StandardScaler`.
- **Classification Models**: Trains and compares three models: Logistic Regression, Random Forest, and XGBoost.
- **Evaluation & Insights**: Evaluates model performance, extracts feature importance, generates business-actionable insights, and saves predictions to `test_predictions.csv`.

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

## Evaluation Metrics Explained
- **Accuracy**: The overall percentage of customers the model correctly classified as either staying or leaving. While useful, it can be misleading in imbalanced datasets.
- **Recall**: The percentage of *actual* churners that the model successfully found. High recall is critical in churn prediction so you don't miss at-risk customers.
- **ROC-AUC**: Measures the model's overall ability to distinguish between customers who churn and those who stay, across all possible probability thresholds.
