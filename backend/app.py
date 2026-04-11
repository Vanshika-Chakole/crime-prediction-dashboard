import os, json
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask import session, redirect, url_for
import joblib

BASE_DIR   = os.path.dirname(__file__)
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_PATH  = os.path.join(BASE_DIR, "data", "ncrb_india_crime.csv")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "../frontend/templates"),
    static_folder=os.path.join(BASE_DIR, "../frontend/static")
)

app.secret_key = "vanshika2005"

USERS = {
    "admin": "1234",
    "user": "pass"
} 

# ── CORS helper ──────────────────────────────────────────────────────────────
@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"]  = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return resp

# ── Load assets ──────────────────────────────────────────────────────────────
def _load():
    rf        = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    gb        = joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))
    le_state  = joblib.load(os.path.join(MODEL_DIR, "le_state.pkl"))
    le_crime  = joblib.load(os.path.join(MODEL_DIR, "le_crime.pkl"))
    le_urban  = joblib.load(os.path.join(MODEL_DIR, "le_urban.pkl"))
    le_season = joblib.load(os.path.join(MODEL_DIR, "le_season.pkl"))
    le_risk   = joblib.load(os.path.join(MODEL_DIR, "le_risk.pkl"))
    metrics   = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
    df        = pd.read_csv(DATA_PATH)
    return rf, gb, le_state, le_crime, le_urban, le_season, le_risk, metrics, df

rf, gb, le_state, le_crime, le_urban, le_season, le_risk, metrics, df = _load()

SEASON_MAP = {
    1:"Winter",2:"Winter",3:"Summer",4:"Summer",5:"Summer",
    6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",
    10:"Autumn",11:"Autumn",12:"Winter"
}

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username in USERS and USERS[username] == password:
            session["user"] = username
            return redirect(url_for("index"))
        else:
            return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))
 
@app.route("/api/meta")
def meta():
    return jsonify({
        "states":       metrics["states"],
        "crime_types":  metrics["crime_classes"],
        "rf_accuracy":  metrics["rf_accuracy"],
        "xgb_accuracy": metrics["xgb_accuracy"],
        "total_records": len(df),
        "years": sorted(df["year"].unique().tolist()),
    })

@app.route("/api/predict", methods=["POST","OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    body = request.get_json(force=True)
    try:
        state      = body["state"]
        crime_type = body["crime_type"]
        year       = int(body["year"])
        month      = int(body["month"])
        urban      = body.get("urban_rural", "Urban")
        pop        = float(body.get("population_lakh", 200))
        police     = float(body.get("police_stations", 300))
        literacy   = float(body.get("literacy_rate", 70))
        unemploy   = float(body.get("unemployment_rate", 8))
        poverty    = float(body.get("poverty_index", 0.3))

        season = SEASON_MAP[month]

        feat = pd.DataFrame([{
            "year": year, "month": month,
            "state_enc":  le_state.transform([state])[0],
            "crime_enc":  le_crime.transform([crime_type])[0],
            "urban_enc":  le_urban.transform([urban])[0],
            "season_enc": le_season.transform([season])[0],
            "population_lakh": pop,
            "police_stations": police,
            "literacy_rate": literacy,
            "unemployment_rate": unemploy,
            "poverty_index": poverty,
        }])

        rf_pred  = le_risk.inverse_transform(rf.predict(feat))[0]
        gb_pred  = le_risk.inverse_transform(gb.predict(feat))[0]
        rf_proba = rf.predict_proba(feat)[0].tolist()
        gb_proba = gb.predict_proba(feat)[0].tolist()

        risk_colors = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}

        return jsonify({
            "rf_prediction":  rf_pred,
            "gb_prediction":  gb_pred,
            "rf_probability": {c: round(p*100,1) for c,p in zip(le_risk.classes_, rf_proba)},
            "gb_probability": {c: round(p*100,1) for c,p in zip(le_risk.classes_, gb_proba)},
            "rf_color":  risk_colors.get(rf_pred, "#888"),
            "gb_color":  risk_colors.get(gb_pred, "#888"),
            "season": season,
            "inputs": body,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/analytics")
def analytics():
    # Crime by state totals
    by_state = df.groupby("state")["crime_count"].sum().sort_values(ascending=False).head(15)
    # Crime by type totals
    by_type  = df.groupby("crime_type")["crime_count"].sum().sort_values(ascending=False)
    # Year trend
    by_year  = df.groupby("year")["crime_count"].sum()
    # Month heatmap
    by_month = df.groupby("month")["crime_count"].sum()
    # Top state per crime
    top_state_crime = df.groupby(["crime_type","state"])["crime_count"].sum().reset_index()
    top_state_crime = top_state_crime.loc[top_state_crime.groupby("crime_type")["crime_count"].idxmax()]

    return jsonify({
        "by_state":  {"labels": by_state.index.tolist(), "values": by_state.values.tolist()},
        "by_type":   {"labels": by_type.index.tolist(),  "values": by_type.values.tolist()},
        "by_year":   {"labels": by_year.index.tolist(),  "values": by_year.values.tolist()},
        "by_month":  {"labels": by_month.index.tolist(), "values": by_month.values.tolist()},
        "top_state_per_crime": top_state_crime[["crime_type","state","crime_count"]].to_dict("records"),
    })


@app.route("/api/hotspots")
def hotspots():
    state_f = request.args.get("state", None)
    year_f  = request.args.get("year",  None)
    crime_f = request.args.get("crime", None)

    fdf = df.copy()
    if state_f and state_f != "All": fdf = fdf[fdf["state"] == state_f]
    if year_f  and year_f  != "All": fdf = fdf[fdf["year"]  == int(year_f)]
    if crime_f and crime_f != "All": fdf = fdf[fdf["crime_type"] == crime_f]

    grouped = fdf.groupby(["state","latitude","longitude"]).agg(
        total_crimes=("crime_count","sum"),
        top_crime=("crime_type", lambda x: x.value_counts().index[0])
    ).reset_index()

    # Normalize radius for map
    max_c = grouped["total_crimes"].max()
    grouped["radius"] = (grouped["total_crimes"] / max_c * 30 + 5).round(1)
    grouped["intensity"] = (grouped["total_crimes"] / max_c).round(3)

    return jsonify(grouped.to_dict("records"))


@app.route("/api/forecast")
def forecast():
    state = request.args.get("state", "Delhi")
    crime = request.args.get("crime", "Theft")

    hist = df[(df["state"]==state) & (df["crime_type"]==crime)].groupby("year")["crime_count"].sum()

    years = hist.index.tolist()
    counts = hist.values.tolist()

    # Linear trend forecast for next 3 years
    if len(years) >= 2:
        z = np.polyfit(years, counts, 1)
        p = np.poly1d(z)
        future_years = [years[-1]+1, years[-1]+2, years[-1]+3]
        future_vals  = [max(0, int(p(y))) for y in future_years]
    else:
        future_years = []
        future_vals  = []

    return jsonify({
        "state": state, "crime": crime,
        "historical": {"years": years, "counts": counts},
        "forecast":   {"years": future_years, "counts": future_vals},
    })


@app.route("/api/stats")
def stats():
    total_crimes  = int(df["crime_count"].sum())
    avg_per_state = int(df.groupby("state")["crime_count"].sum().mean())
    highest_state = df.groupby("state")["crime_count"].sum().idxmax()
    highest_crime = df.groupby("crime_type")["crime_count"].sum().idxmax()
    yoy = df.groupby("year")["crime_count"].sum()
    growth = round((yoy.iloc[-1] - yoy.iloc[0]) / yoy.iloc[0] * 100, 1)

    return jsonify({
        "total_crimes":   total_crimes,
        "avg_per_state":  avg_per_state,
        "highest_state":  highest_state,
        "highest_crime":  highest_crime,
        "yoy_growth_pct": growth,
        "rf_accuracy":    metrics["rf_accuracy"],
        "xgb_accuracy":   metrics["xgb_accuracy"],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
