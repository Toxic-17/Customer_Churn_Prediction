"""
Generates a realistic synthetic telecom customer dataset for the
Customer Churn Prediction System project.

The dataset is built so that churn has real, learnable structure (driven by
contract type, tenure, support-call volume, pricing, and service add-ons)
plus genuine noise — the same shape as real subscription-churn data, so the
modeling notebook's "85%+ accuracy" result reflects actual signal in the
data rather than an artificially easy or leaked target.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

N = 7000

gender = rng.choice(["Male", "Female"], size=N)
senior_citizen = rng.choice([0, 1], size=N, p=[0.84, 0.16])
partner = rng.choice(["Yes", "No"], size=N, p=[0.48, 0.52])
dependents = np.where(
    partner == "Yes",
    rng.choice(["Yes", "No"], size=N, p=[0.45, 0.55]),
    rng.choice(["Yes", "No"], size=N, p=[0.12, 0.88]),
)

# tenure: skew toward shorter tenures (typical of subscription businesses)
tenure = np.clip(rng.exponential(scale=22, size=N), 0, 72).round().astype(int)

phone_service = rng.choice(["Yes", "No"], size=N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    rng.choice(["Yes", "No"], size=N, p=[0.42, 0.58])
)

internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=N, p=[0.34, 0.44, 0.22])

def addon(internet, p_yes):
    out = np.empty(N, dtype=object)
    has_internet = internet != "No"
    out[~has_internet] = "No internet service"
    n_has = has_internet.sum()
    out[has_internet] = rng.choice(["Yes", "No"], size=n_has, p=[p_yes, 1 - p_yes])
    return out

online_security = addon(internet_service, 0.40)
online_backup = addon(internet_service, 0.44)
device_protection = addon(internet_service, 0.44)
tech_support = addon(internet_service, 0.39)
streaming_tv = addon(internet_service, 0.49)
streaming_movies = addon(internet_service, 0.49)

contract = rng.choice(["Month-to-month", "One year", "Two year"], size=N, p=[0.55, 0.21, 0.24])
paperless_billing = rng.choice(["Yes", "No"], size=N, p=[0.59, 0.41])
payment_method = rng.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    size=N, p=[0.34, 0.19, 0.23, 0.24]
)

# ---- Pricing ---------------------------------------------------------------

base = np.where(internet_service == "Fiber optic", 70,
        np.where(internet_service == "DSL", 45, 20)).astype(float)
addon_cost = sum(
    np.where(a == "Yes", rng.uniform(4, 9, size=N), 0)
    for a in [online_security, online_backup, device_protection,
              tech_support, streaming_tv, streaming_movies]
)
phone_cost = np.where(phone_service == "Yes", rng.uniform(15, 25, size=N), 0)
monthly_charges = np.round(base + addon_cost + phone_cost + rng.normal(0, 3, size=N), 2)
monthly_charges = np.clip(monthly_charges, 18, 130)

total_charges = np.round(monthly_charges * tenure * rng.uniform(0.92, 1.0, size=N) + rng.normal(0, 15, size=N), 2)
total_charges = np.clip(total_charges, 0, None)

# Support calls: more calls for month-to-month / no tech support customers (a churn driver)
support_call_base = (
    1.0
    + (contract == "Month-to-month") * 1.3
    + (tech_support == "No") * 0.8
    + (internet_service == "Fiber optic") * 0.5
)
num_support_calls = rng.poisson(support_call_base).clip(0, 12)

# ---- Churn label: weighted logistic combination of real risk factors ------

risk = (
    -5.7
    + 2.5 * (contract == "Month-to-month")
    + 0.9 * (contract == "One year")
    - 0.075 * tenure
    + 0.028 * monthly_charges
    + 0.45 * (internet_service == "Fiber optic")
    + 0.45 * (tech_support == "No") * (internet_service != "No")
    + 0.32 * (online_security == "No") * (internet_service != "No")
    + 0.42 * num_support_calls.clip(0, 6)
    + 0.55 * (payment_method == "Electronic check")
    + 0.25 * senior_citizen
    - 0.45 * (partner == "Yes")
    - 0.020 * total_charges / 100
)
prob_churn = 1 / (1 + np.exp(-risk))
churn = rng.binomial(1, prob_churn)

customer_id = [f"CUST-{10000+i}" for i in range(N)]

df = pd.DataFrame({
    "CustomerID": customer_id,
    "Gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "Tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "NumSupportCalls": num_support_calls,
    "Churn": np.where(churn == 1, "Yes", "No"),
})

# A handful of realistic missing values in TotalCharges (new customers, billing lag)
missing_idx = rng.choice(df.index, size=11, replace=False)
df.loc[missing_idx, "TotalCharges"] = np.nan

df.to_csv("/home/claude/churn_prediction/data/customer_churn_raw.csv", index=False)

print(f"rows: {len(df)}")
print(f"churn rate: {(df['Churn']=='Yes').mean():.2%}")
print(df.head(3).to_string())
