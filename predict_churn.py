"""
Loads the trained churn model and scores new customers.

This is the "production" piece of the project: the notebook trains and
evaluates the model; this script is what a retention team or a scheduled
job would actually run to get a churn-risk score for each current customer.

Usage:
    python predict_churn.py                      # scores data/customer_churn_raw.csv
    python predict_churn.py path/to/new_data.csv  # scores any CSV with the same columns
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "churn_model.pkl"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the preprocessing/feature-engineering done in the notebook."""
    data = df.copy()
    data["TotalCharges"] = data["TotalCharges"].fillna(data["MonthlyCharges"] * data["Tenure"])

    data["TenureBucket"] = pd.cut(
        data["Tenure"], bins=[-1, 6, 12, 24, 48, 100],
        labels=["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49mo+"]
    )
    data["AvgMonthlySpend"] = (data["TotalCharges"] / data["Tenure"].replace(0, 1)).round(2)
    data["HighSupportContact"] = (data["NumSupportCalls"] >= 4).astype(int)
    data["NumAddOnServices"] = (
        (data["OnlineSecurity"] == "Yes").astype(int)
        + (data["OnlineBackup"] == "Yes").astype(int)
        + (data["DeviceProtection"] == "Yes").astype(int)
        + (data["TechSupport"] == "Yes").astype(int)
        + (data["StreamingTV"] == "Yes").astype(int)
        + (data["StreamingMovies"] == "Yes").astype(int)
    )
    return data


def score(input_csv: Path) -> pd.DataFrame:
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    scaler = artifact["scaler"]
    uses_scaling = artifact["uses_scaling"]

    raw = pd.read_csv(input_csv)
    customer_ids = raw["CustomerID"] if "CustomerID" in raw.columns else pd.Series(range(len(raw)))

    data = engineer_features(raw.drop(columns=["CustomerID", "Churn"], errors="ignore"))
    categorical_cols = data.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

    # Align columns exactly to what the model was trained on (missing -> 0, extra -> dropped)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    X = scaler.transform(encoded) if uses_scaling else encoded
    churn_proba = model.predict_proba(X)[:, 1]
    churn_pred = model.predict(X)

    result = pd.DataFrame({
        "CustomerID": customer_ids,
        "ChurnRiskScore": churn_proba.round(4),
        "PredictedChurn": pd.Series(churn_pred).map({1: "Yes", 0: "No"}),
        "RiskTier": pd.cut(churn_proba, bins=[-0.01, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"]),
    })
    return result.sort_values("ChurnRiskScore", ascending=False)


if __name__ == "__main__":
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "customer_churn_raw.csv"
    scored = score(input_path)

    out_path = BASE / "outputs" / "churn_risk_scores.csv"
    out_path.parent.mkdir(exist_ok=True)
    scored.to_csv(out_path, index=False)

    print(f"Scored {len(scored)} customers -> {out_path}")
    print(f"\nHigh-risk customers: {(scored['RiskTier'] == 'High').sum()}")
    print("\nTop 10 highest churn-risk customers:")
    print(scored.head(10).to_string(index=False))
