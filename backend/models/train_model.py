import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib, json, os

BASE      = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE, "../data/ncrb_india_crime.csv")

def train():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    # Feature engineering
    df["crime_rate_per_lakh"] = df["crime_count"] / df["population_lakh"]
    df["season"] = df["month"].apply(lambda m:
        "Winter"  if m in [12,1,2] else
        "Summer"  if m in [3,4,5]  else
        "Monsoon" if m in [6,7,8,9] else "Autumn"
    )

    # Target: risk level (Low / Medium / High) based on crime rate per lakh
    q33 = df["crime_rate_per_lakh"].quantile(0.33)
    q66 = df["crime_rate_per_lakh"].quantile(0.66)
    df["risk_level"] = pd.cut(
        df["crime_rate_per_lakh"],
        bins=[-np.inf, q33, q66, np.inf],
        labels=["Low", "Medium", "High"]
    )

    # Encoders
    le_state  = LabelEncoder()
    le_crime  = LabelEncoder()
    le_urban  = LabelEncoder()
    le_season = LabelEncoder()
    le_risk   = LabelEncoder()

    df["state_enc"]  = le_state.fit_transform(df["state"])
    df["crime_enc"]  = le_crime.fit_transform(df["crime_type"])
    df["urban_enc"]  = le_urban.fit_transform(df["urban_rural"])
    df["season_enc"] = le_season.fit_transform(df["season"])
    df["risk_enc"]   = le_risk.fit_transform(df["risk_level"])

    FEATURES = [
        "year", "month", "state_enc", "crime_enc", "urban_enc", "season_enc",
        "population_lakh", "police_stations", "literacy_rate",
        "unemployment_rate", "poverty_index"
    ]

    X = df[FEATURES]; y = df["risk_enc"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    rf_acc = accuracy_score(yte, rf.predict(Xte))
    print(f"  RF  Accuracy: {rf_acc*100:.2f}%")

    print("Training Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42)
    gb.fit(Xtr, ytr)
    gb_acc = accuracy_score(yte, gb.predict(Xte))
    print(f"  GBM Accuracy: {gb_acc*100:.2f}%")

    # Save
    joblib.dump(rf,        os.path.join(BASE, "rf_model.pkl"))
    joblib.dump(gb,        os.path.join(BASE, "xgb_model.pkl"))
    joblib.dump(le_state,  os.path.join(BASE, "le_state.pkl"))
    joblib.dump(le_crime,  os.path.join(BASE, "le_crime.pkl"))
    joblib.dump(le_urban,  os.path.join(BASE, "le_urban.pkl"))
    joblib.dump(le_season, os.path.join(BASE, "le_season.pkl"))
    joblib.dump(le_risk,   os.path.join(BASE, "le_risk.pkl"))
    joblib.dump({"q33": q33, "q66": q66}, os.path.join(BASE, "quantiles.pkl"))

    metrics = {
        "rf_accuracy":  round(rf_acc*100, 2),
        "xgb_accuracy": round(gb_acc*100, 2),
        "features": FEATURES,
        "risk_classes": list(le_risk.classes_),
        "crime_classes": list(le_crime.classes_),
        "states": list(le_state.classes_),
    }
    with open(os.path.join(BASE, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("All models saved!")
    return metrics

if __name__ == "__main__":
    train()
