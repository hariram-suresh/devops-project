from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

app = Flask(__name__)

# ── Train model on startup ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Teen_Mental_Health_Dataset.csv")

df = pd.read_csv(DATA_PATH)

# Binary label: stressed if combined stress+anxiety score is high
# (stress_level alone is uncorrelated with behaviours in this dataset;
#  combining it with anxiety_level yields a meaningful, predictable target)
df["stressed"] = ((df["stress_level"] + df["anxiety_level"]) > 10).astype(int)

# Encode categoricals
le_gender   = LabelEncoder().fit(df["gender"])
le_platform = LabelEncoder().fit(df["platform_usage"])
le_social   = LabelEncoder().fit(df["social_interaction_level"])

df["gender_enc"]   = le_gender.transform(df["gender"])
df["platform_enc"] = le_platform.transform(df["platform_usage"])
df["social_enc"]   = le_social.transform(df["social_interaction_level"])

FEATURES = [
    "age", "gender_enc", "daily_social_media_hours", "platform_enc",
    "sleep_hours", "screen_time_before_sleep", "academic_performance",
    "physical_activity", "social_enc", "anxiety_level", "addiction_level"
]

X = df[FEATURES]
y = df["stressed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"✅  Model trained — test accuracy: {accuracy:.2%}")

# Feature importances for display
importance_map = dict(zip(FEATURES, model.feature_importances_))

# ── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", accuracy=round(accuracy * 100, 1))


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        gender_enc   = int(le_gender.transform([data["gender"]])[0])
        platform_enc = int(le_platform.transform([data["platform_usage"]])[0])
        social_enc   = int(le_social.transform([data["social_interaction_level"]])[0])

        features = np.array([[
            float(data["age"]),
            gender_enc,
            float(data["daily_social_media_hours"]),
            platform_enc,
            float(data["sleep_hours"]),
            float(data["screen_time_before_sleep"]),
            float(data["academic_performance"]),
            float(data["physical_activity"]),
            social_enc,
            float(data["anxiety_level"]),
            float(data["addiction_level"]),
        ]])

        prediction  = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])

        # Top contributing factors
        feat_vals    = features[0]
        contributions = {
            FEATURES[i]: float(feat_vals[i]) * model.feature_importances_[i]
            for i in range(len(FEATURES))
        }
        top_factors = sorted(contributions, key=contributions.get, reverse=True)[:3]
        factor_labels = {
            "age": "Age",
            "gender_enc": "Gender",
            "daily_social_media_hours": "Social Media Usage",
            "platform_enc": "Platform",
            "sleep_hours": "Sleep Duration",
            "screen_time_before_sleep": "Screen Time Before Sleep",
            "academic_performance": "Academic Performance",
            "physical_activity": "Physical Activity",
            "social_enc": "Social Interaction",
            "anxiety_level": "Anxiety Level",
            "addiction_level": "Addiction Level",
        }
        top_factors_readable = [factor_labels.get(f, f) for f in top_factors]

        return jsonify({
            "stressed": prediction,
            "probability": round(probability * 100, 1),
            "top_factors": top_factors_readable,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
