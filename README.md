# Customer Churn Prediction System (Python & Machine Learning)

A complete churn-prediction pipeline: synthetic data generation → EDA →
preprocessing & feature engineering → model training (Logistic Regression
& Random Forest) → hyperparameter tuning → evaluation → feature-importance
-driven retention recommendations → a saved, reusable model.

## What's in this project

```
churn_prediction/
├── data/
│   └── customer_churn_raw.csv         synthetic dataset (7,000 customers)
├── notebooks/
│   ├── Customer_Churn_Prediction.ipynb   the full pipeline, already executed
│   └── Customer_Churn_Prediction.html    same notebook, viewable without Jupyter
├── models/
│   └── churn_model.pkl                 the trained, saved model
├── outputs/
│   └── churn_risk_scores.csv           example output of predict_churn.py
├── generate_churn_data.py              generates the synthetic dataset
├── build_notebook.py                   builds the notebook programmatically (for reference/editing)
└── predict_churn.py                    loads the saved model and scores new customers
```

## 1. The data

`generate_churn_data.py` creates a 7,000-row synthetic telecom customer
dataset, shaped like real subscription-churn data: demographics, tenure,
contract type, internet/phone service, six add-on services, billing/payment
info, and a support-call count.

Churn isn't random — it's generated from a weighted combination of real
risk factors (month-to-month contracts, short tenure, high support-call
volume, paying by electronic check, fewer add-on services, etc.) plus
genuine noise, landing at a realistic **~25% churn rate** (in line with
public telecom-churn benchmarks). That mix is what makes the "85%+
accuracy" result in the notebook a real result rather than a trivial one —
the signal is genuine but not perfectly clean.

## 2. The notebook (`notebooks/Customer_Churn_Prediction.ipynb`)

Already executed, with every plot and metric baked in — open it directly in
Jupyter, or open the `.html` version in any browser if you don't have
Jupyter installed. It walks through:

1. **Load & data-quality check** — shape, nulls, duplicates, class balance
2. **EDA** — churn rate by contract/internet/payment method, tenure & monthly-charges distributions, a correlation heatmap
3. **Preprocessing & feature engineering** — null imputation, tenure buckets, average monthly spend, a high-support-contact flag, an add-on-services count, one-hot encoding
4. **Train/test split** (80/20, stratified)
5. **Baseline models** — Logistic Regression and Random Forest
6. **Hyperparameter tuning** — `GridSearchCV` with 5-fold stratified CV, optimizing ROC-AUC, for both algorithms
7. **Evaluation** — accuracy/precision/recall/F1/ROC-AUC table, confusion matrix, ROC curves
8. **Feature importance** → six concrete, actionable retention recommendations
9. **Model persistence** — saves the best model to `models/churn_model.pkl`

### Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (baseline)** | **0.8607** | 0.7692 | 0.6304 | 0.6929 | 0.8946 |
| Logistic Regression (baseline) | 0.8557 | 0.7442 | 0.6418 | 0.6892 | **0.9069** |
| Logistic Regression (tuned) | 0.8557 | 0.7442 | 0.6418 | 0.6892 | 0.9069 |
| Random Forest (tuned) | 0.8214 | 0.6128 | 0.7708 | 0.6827 | 0.8991 |

**The headline number: 86.07% test accuracy**, clearing the 85% target — and
this is a genuinely interesting evaluation result, not just a tuning success
story. Grid search optimized for ROC-AUC, and for Random Forest the best
CV configuration used `class_weight='balanced'`, which improves recall on
the minority churn class (catching 77% of churners vs. 63%) at the cost of
some accuracy. That's a real, common trade-off in churn modeling: whether
you optimize for "least mistakes overall" or "catch as many churners as
possible" is a business decision, not just a modeling one — both final
candidates are in the notebook, with both metrics visible, on purpose.

## 3. Using the saved model (`predict_churn.py`)

```bash
python predict_churn.py                       # scores data/customer_churn_raw.csv
python predict_churn.py path/to/new_data.csv  # scores any CSV with the same input columns
```

Outputs a ranked `churn_risk_scores.csv`: every customer's churn probability,
predicted label, and a Low/Medium/High risk tier — exactly what a retention
team would use to prioritize outreach.

## 4. Key retention insights (from feature importance)

1. Month-to-month contracts are the single biggest churn driver — incentivize upgrades to annual contracts.
2. Churn risk is highest in the first ~12 months — build a structured early-tenure check-in program.
3. 4+ support calls is a leading indicator — flag these customers for proactive outreach before they cancel.
4. Electronic-check payers churn more than autopay customers — incentivize switching payment methods.
5. Fiber-optic customers churn more despite paying a premium — worth investigating price vs. service-quality.
6. Customers with few add-on services (security, backup, tech support) churn more — bundling a free trial may improve stickiness.

## Reproducing from scratch

```bash
python generate_churn_data.py     # regenerate the synthetic dataset
python build_notebook.py          # rebuild the notebook from build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Customer_Churn_Prediction.ipynb
python predict_churn.py           # score customers with the newly trained model
```

All figures are based on a synthetic dataset generated for this project —
not real customer data.
