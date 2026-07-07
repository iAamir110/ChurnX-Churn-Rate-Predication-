# Project Report — Customer Churn Prediction (ChurnX)

## 1. Business Problem

Customer churn — when a customer stops doing business with a company — is one of the most expensive problems telecom providers face, since acquiring a new customer typically costs far more than retaining an existing one. This project builds a machine learning model that predicts the probability that a given customer will churn, and surfaces the factors driving that risk, so retention teams can act before the customer leaves.

## 2. Dataset

- **Source:** Telco Customer Churn dataset (IBM sample dataset)
- **Rows:** 7,043 customers (7,021 after removing duplicates)
- **Columns:** 21 (demographics, account information, subscribed services, and the `Churn` target)
- **Target distribution:** 26.54% churned, 73.46% retained — a moderately imbalanced target

## 3. Data Cleaning & Preprocessing

| Issue | Resolution |
|---|---|
| `TotalCharges` stored as text with blank values for new customers | Converted to numeric, missing values imputed with the median |
| `customerID` column | Dropped — pure identifier, no predictive signal |
| Duplicate rows | Removed (22 duplicate rows dropped) |
| `SeniorCitizen` encoded as 0/1 | Mapped to Yes/No for consistent categorical treatment |
| Categorical features | One-hot encoded with `drop_first=True` to avoid multicollinearity |
| Numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) | Standardized with `StandardScaler` for the Logistic Regression model |

## 4. Exploratory Data Analysis — Key Findings

- **Contract type is the single strongest churn signal.** Month-to-month customers churn at roughly 15x the rate of two-year contract customers.
- **Fiber optic internet customers churn more** than DSL or no-internet customers, despite fiber typically being the premium offering — suggesting a pricing or service-quality issue worth investigating.
- **Churned customers have higher average monthly charges and lower average tenure** than retained customers — churn tends to happen early in the customer lifecycle.
- Numeric features `tenure`, `MonthlyCharges`, and `TotalCharges` are correlated with each other (longer tenure naturally produces higher total charges), which is expected and doesn't introduce redundant signal once contract and service features are included.

## 5. Model Development

Three classifiers were trained on an 80/20 train-test split (stratified on the target) and compared on accuracy, precision, recall, F1-score, ROC-AUC, and log loss:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Log Loss |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.803** | 0.660 | 0.527 | 0.586 | **0.840** | **0.421** |
| Random Forest | 0.801 | 0.668 | 0.497 | 0.570 | 0.838 | 0.423 |
| Decision Tree | 0.788 | 0.614 | 0.535 | 0.572 | 0.808 | 0.916 |

**Selected model: Logistic Regression.** It achieves the best ROC-AUC and by far the best (lowest) log loss, meaning its predicted probabilities are the most reliable of the three — important for a dashboard that reports a confidence score, not just a Yes/No label. It is also the most interpretable of the three, since its coefficients map directly to each feature's direction and strength of effect.

## 6. Feature Importance

The top features driving churn predictions (by absolute coefficient magnitude for Logistic Regression):

1. `Contract_Month-to-month` (short-term contracts)
2. `MonthlyCharges`
3. `TotalCharges`
4. `tenure`
5. `InternetService_Fiber optic`

See `reports/feature_importance.csv` for the full ranked list.

## 7. Recommendations

- **Incentivize contract upgrades.** Offering a discount to move month-to-month customers to a one- or two-year contract is likely to meaningfully reduce churn, given how large the contract effect is.
- **Investigate fiber optic service quality/pricing.** Since fiber customers churn more despite paying a premium, this points to a service or pricing problem worth a dedicated review.
- **Target retention outreach at low-tenure, high-monthly-charge customers** — this segment has the highest churn risk according to the model.

## 8. Deliverables

- Cleaned dataset: `data/processed/cleaned_data.csv`
- Jupyter Notebook: `notebooks/main.ipynb`
- Trained model + artifacts: `models/`
- Streamlit dashboard: `dashboard/app.py`
- This report: `reports/Project_Report.md`
