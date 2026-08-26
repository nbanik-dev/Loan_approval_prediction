# 🏦 Loan Approval Prediction

Predicts whether a loan application will be **approved or rejected** based on the applicant's financial profile.

## Problem Statement
Manual loan evaluation is slow and inconsistent. This ML system automates the decision and provides instant predictions with actionable feedback.

## Dataset
- **Type:** Synthetic (1500 records)
- **Features:** income, credit_score, loan_amount, loan_term, employment_years, dti_ratio, num_credit_lines
- **Target:** Approved (0 = Rejected, 1 = Approved)
- **Approval Rate:** ~36%

## Models & Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression ✅ | 86.0% | 86.0% | 86.0% | 81.1% |
| Decision Tree | 76.3% | 76.0% | 76.3% | 68.4% |
| Random Forest | 82.7% | 83.0% | 82.7% | 74.8% |

## How to Run
```bash
pip install -r requirements.txt
python generate_data.py
python -m streamlit run app.py
```

## App Features
- 🔮 Predict loan approval with probability and improvement tips
- 📊 Model comparison table and chart
- 🔥 Confusion matrix for each model
- 📈 Credit score distribution insights

## Screenshots
> Add screenshots here after running the app
