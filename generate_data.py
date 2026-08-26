import numpy as np
import pandas as pd

np.random.seed(42)
N = 1500

income           = np.random.randint(20000, 150001, N)
credit_score     = np.random.randint(300, 851, N)
loan_amount      = np.random.randint(5000, 50001, N)
loan_term        = np.random.choice([12, 24, 36, 60, 120, 180, 240, 360], N)
employment_years = np.round(np.random.uniform(0, 30, N), 1)
dti_ratio        = np.round(np.random.uniform(0.05, 0.65, N), 2)   # debt-to-income
num_credit_lines = np.random.randint(1, 16, N)

# Approval logic
approve_score = (
    (credit_score - 300) / 550 * 0.40
    + income / 150000    * 0.25
    + employment_years / 30 * 0.15
    - dti_ratio          * 0.30
    - (loan_amount / income) * 0.20
    + np.random.normal(0, 0.08, N)
)
approved = (approve_score > 0.30).astype(int)

df = pd.DataFrame({
    "income":           income,
    "credit_score":     credit_score,
    "loan_amount":      loan_amount,
    "loan_term":        loan_term,
    "employment_years": employment_years,
    "dti_ratio":        dti_ratio,
    "num_credit_lines": num_credit_lines,
    "Approved":         approved,
})
df.to_csv("loan_data.csv", index=False)
print(f"✅ loan_data.csv created ({N} rows) | Approval rate: {approved.mean():.1%}")
