
# ML Problem Formulation

## 1. Business Objective

Identify customers who are likely to cancel their
telecommunications subscriptions.

## 2. ML Task

Binary classification.

## 3. Dataset

IBM Telco Customer Churn dataset.

## 4. Target Variable

Churn:
- Yes = 1
- No = 0

## 5. Features

Numerical:
- tenure
- MonthlyCharges
- TotalCharges

Categorical:
- Contract
- PaymentMethod
- InternetService
- TechSupport

## 6. Prediction

Estimate the probability that a customer will churn.

## 7. Evaluation Strategy

Evaluate using:
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

Accuracy alone is insufficient.

## 8. Business Considerations

False negatives:
A customer is predicted not to churn but actually churns.

False positives:
A customer is predicted to churn but actually stays.

We must evaluate the cost of both errors.

## 9. Model Strategy

Establish a baseline using Logistic Regression.

Compare with:
- Decision Tree
- Random Forest
- Gradient Boosting

