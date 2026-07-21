# Customer Churn Prediction - Analysis Report

## What is Customer Churn?
**Customer Churn** (also known as customer attrition) refers to the percentage of customers who stop using a company's product or service during a certain time frame. In the telecommunications industry, it occurs when subscribers cancel their contracts or switch to a competing provider. Predicting churn allows businesses to proactively identify at-risk customers and offer targeted retention strategies to keep them.

## Overview
This report presents the findings from an expanded Exploratory Data Analysis (EDA) on the Telco Customer Churn dataset, as well as the results of training three machine learning models. For setup instructions and project structure, please refer to the main [README.md](README.md).

## Exploratory Data Analysis Findings

The following visualizations have been generated in the `./images` directory to provide deeper insights into customer behavior.

### 1. Demographic Analysis
![Demographics](./images/demographic_analysis.png)
- **Senior Citizens:** While making up a smaller portion of the total base, senior citizens appear to have a higher relative churn rate.
- **Partner & Dependents:** Customers without partners or dependents are significantly more likely to churn, indicating that single users or users without family plans might be less "sticky".

### 2. Service Usage
![Service Usage](./images/service_analysis.png)
- **Internet Service:** Fiber optic customers show a strikingly high churn rate compared to DSL customers. This could indicate issues with fiber optic reliability, pricing, or competition.
- **Tech Support:** Customers without Tech Support churn at a much higher rate. Bundling Tech Support might be a key retention strategy.

### 3. Financial & Payment Behavior
![Financial Behavior](./images/financial_analysis.png)
- **Payment Method:** The `Electronic check` payment method has the highest churn rate by a wide margin compared to automatic payment methods. 
- **Monthly Charges:** The boxplot indicates that customers who churn tend to have higher monthly charges on average.

### 4. Tenure Analysis
![Tenure Analysis](./images/tenure_analysis.png)
- Churn is heavily concentrated in the first few months of a customer's lifespan. If a customer can be retained past the first year, their likelihood of churning drops significantly.

### 5. Correlation Heatmap

A correlation heatmap shows the mathematical relationship between different variables using numbers from -1 to 1
  and a color scale:

  - Positive Values (Closer to 1 / Red/Warm colors): This means the two things increase together. For example, if
  MonthlyCharges and Churn have a positive correlation, it means as monthly charges go up, the likelihood of churn
  also goes up.
  - Negative Values (Closer to -1 / Blue/Cool colors): This means as one thing goes up, the other goes down. For
  instance, tenure and Churn have a strong negative correlation. This proves mathematically that as a customer's
  tenure increases (they stay with the company longer), their chances of churning decrease.
  - Zero or Near-Zero (Neutral colors): This means there is no linear mathematical relationship between the two
  variables.

  The diagonal line across the middle will always be 1 (dark red) because a variable is always perfectly correlated
  with itself!

![Correlation Heatmap](./images/correlation_heatmap.png)

**How to read this heatmap:**
- **The Numbers:** Each cell shows a correlation score between -1 and 1.
- **Positive values (Red/Warm):** As one metric goes up, the other goes up. For example, if `MonthlyCharges` and `Churn` have a positive correlation, it means higher bills are associated with higher churn rates.
- **Negative values (Blue/Cool):** As one metric goes up, the other goes down. For example, `tenure` has a strong negative correlation with `Churn`. This confirms mathematically that the longer a customer stays (higher tenure), the less likely they are to leave (lower churn).
- **Near Zero (Neutral):** There is little to no mathematical relationship between the two variables.



---

## Machine Learning Model Results

We trained three classification models to predict whether a customer will churn.

| Model | Accuracy | Recall | ROC-AUC |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | 80.55% | 55.88% | 84.20% |
| **Random Forest** | 78.57% | 49.20% | 82.46% |
| **XGBoost** | 77.43% | 50.27% | 81.86% |

### Best Model Selection
**Logistic Regression** performed the best in distinguishing between churners and non-churners with an ROC-AUC of 0.8420. 

### What does this mean in real numbers? (Test Set)
- **Total customers tested:** 1409
- **Customers who actually churned:** 374
- **Successfully caught (True Positives):** 209 (These are the customers we can proactively try to save)
- **Missed (False Negatives):** 165 (They will churn without us knowing)
- **False Alarms (False Positives):** 109 (We might waste retention budget on them)

### Top 5 Key Drivers of Churn (Random Forest Feature Importance)
1. **TotalCharges:** (0.1921)
2. **tenure:** (0.1747)
3. **MonthlyCharges:** (0.1684)
4. **PaymentMethod_Electronic check:** (0.0388)
5. **InternetService_Fiber optic:** (0.0386)

## Actionable Recommendations
1. **Focus on Early Retention:** Implement strong onboarding and retention campaigns in the first 6-12 months.
2. **Review Fiber Optic Plans:** Investigate the high churn among fiber optic users. Are the prices too high or the service unreliable?
3. **Encourage Automatic Payments:** Offer incentives (like a small monthly discount) for customers to switch from Electronic Checks to Automatic Credit Card or Bank Transfers.
4. **Bundle Tech Support:** Target customers who don't have Tech Support with special bundle offers to increase stickiness.
