import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, classification_report, confusion_matrix

def load_data():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    data_file = "telco_churn.csv"
    
    if not os.path.exists(data_file):
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, data_file)
        
    df = pd.read_csv(data_file)
    print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def perform_eda(df):
    print("\n--- Exploratory Data Analysis (EDA) ---")
    
    os.makedirs('images', exist_ok=True)
    
    print("\nMissing values in the dataset:")
    # Note: TotalCharges might have empty spaces
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    print(df.isnull().sum()[df.isnull().sum() > 0])
    
    # Save a plot: Churn distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='Churn', data=df)
    plt.title("Distribution of Customer Churn")
    plt.tight_layout()
    plt.savefig('images/churn_distribution.png')
    plt.close()
    
    # Save a plot: Churn by Contract Type
    plt.figure(figsize=(8,5))
    sns.countplot(x='Contract', hue='Churn', data=df)
    plt.title("Churn Rate by Contract Type")
    plt.tight_layout()
    plt.savefig('images/churn_by_contract.png')
    plt.close()

    # 1. Demographic Analysis
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    sns.countplot(x='SeniorCitizen', hue='Churn', data=df, ax=axes[0])
    axes[0].set_title('Churn by Senior Citizen')
    sns.countplot(x='Partner', hue='Churn', data=df, ax=axes[1])
    axes[1].set_title('Churn by Partner')
    sns.countplot(x='Dependents', hue='Churn', data=df, ax=axes[2])
    axes[2].set_title('Churn by Dependents')
    plt.tight_layout()
    plt.savefig('images/demographic_analysis.png')
    plt.close()

    # 2. Service & Product Usage Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x='InternetService', hue='Churn', data=df, ax=axes[0])
    axes[0].set_title('Churn by Internet Service')
    sns.countplot(x='TechSupport', hue='Churn', data=df, ax=axes[1])
    axes[1].set_title('Churn by Tech Support')
    plt.tight_layout()
    plt.savefig('images/service_analysis.png')
    plt.close()

    # 3. Financial & Payment Behavior
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x='PaymentMethod', hue='Churn', data=df, ax=axes[0])
    axes[0].set_title('Churn by Payment Method')
    axes[0].tick_params(axis='x', rotation=45)
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[1])
    axes[1].set_title('Monthly Charges vs Churn')
    plt.tight_layout()
    plt.savefig('images/financial_analysis.png')
    plt.close()

    # 4. Tenure Analysis
    if 'tenure' in df.columns:
        plt.figure(figsize=(10,5))
        sns.histplot(data=df, x='tenure', hue='Churn', multiple="stack", bins=36)
        plt.title("Churn Stacked Histogram by Tenure")
        plt.tight_layout()
        plt.savefig('images/tenure_analysis.png')
        plt.close()
    
    # 5. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    df_numeric = df.copy()
    if df_numeric['Churn'].dtype == 'O':
        df_numeric['Churn'] = df_numeric['Churn'].map({'Yes': 1, 'No': 0})
    for col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        if col in df_numeric.columns and df_numeric[col].dtype == 'O':
            df_numeric[col] = df_numeric[col].map({'Yes': 1, 'No': 0})
    numeric_cols = df_numeric.select_dtypes(include=[np.number]).columns
    corr = df_numeric[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig('images/correlation_heatmap.png')
    plt.close()
    
    print("Saved all EDA visualizations to the './images' directory.")

def preprocess_data(df):
    print("\n--- Data Preprocessing ---")
    
    # Fix TotalCharges missing values (coerce made them NaN)
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # Drop customer ID as it's not useful for prediction
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        
    # Convert Target 'Churn' to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # One-Hot Encoding for categorical variables
    categorical_cols = X.select_dtypes(include=['object', 'str']).columns
    numeric_cols = X.select_dtypes(exclude=['object']).columns
    
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    print(f"Data preprocessed. Training shape: {X_train.shape}, Testing shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test):
    print("\n--- Model Training & Evaluation ---")
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Recall": rec,
            "ROC-AUC": auc
        })
        
        print(f"Results for {name}:")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
    
    print("\n--- Summary Comparison ---")
    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print(results_df.to_string(index=False))
    
    print("\n=====================================================")
    print("      Meaningful Insights & Business Value           ")
    print("=====================================================")
    
    # 1. Best Model Context
    best_model_name = results_df.iloc[0]["Model"]
    print(f"\n1. Best Model Selection:")
    print(f"   The {best_model_name} model performed the best in distinguishing between")
    print("   churners and non-churners (highest ROC-AUC).")
    
    # 2. Confusion Matrix of Best Model
    best_model = models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    tn, fp, fn, tp = cm.ravel()
    
    print("\n2. What does this mean in real numbers? (Test Set)")
    print(f"   - Total customers tested: {len(y_test)}")
    print(f"   - Customers who actually churned: {tp + fn}")
    print(f"   - We successfully caught (True Positives): {tp} (These are the ones we can proactively save)")
    print(f"   - We missed (False Negatives): {fn} (They will churn without us knowing)")
    print(f"   - False Alarms (False Positives): {fp} (We might waste retention budget on them)")
    
    # 3. Feature Importance (Using Random Forest as a representative model)
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    feature_names = X_train.columns
    
    feat_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(5)
    
    print("\n3. Top 5 Key Drivers of Churn (Why are they leaving?):")
    for idx, row in feat_df.iterrows():
        print(f"   * {row['Feature']}: {row['Importance']:.4f}")
        
    print("\n=> Actionable Recommendation:")
    print("   Focus retention efforts (like discounts or loyalty programs) on customers")
    print("   flagged by the model, particularly addressing the top drivers mentioned above.")

    print("\n--- Saving Predictions ---")
    # Save test set predictions to a CSV for actual use
    test_results = X_test.copy()
    test_results['Predicted_Churn_Prob'] = best_model.predict_proba(X_test)[:, 1]
    test_results['Predicted_Churn_Class'] = y_pred_best
    test_results['Actual_Churn'] = y_test
    
    test_results.to_csv('test_predictions.csv', index=False)
    print("Saved 'test_predictions.csv' with the probabilities of churn for the test dataset.")

def main():
    print("=====================================================")
    print("      Customer Churn Prediction (Telecom Data)       ")
    print("=====================================================\n")
    
    df = load_data()
    perform_eda(df)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    train_and_evaluate(X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()
