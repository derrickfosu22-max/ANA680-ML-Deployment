"""
Flask web application for Student Performance Math Score prediction.
"""

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

# Valid choices for the form dropdowns
GENDER_OPTIONS = ["female", "male"]
RACE_OPTIONS = ["group A", "group B", "group C", "group D", "group E"]
EDUCATION_OPTIONS = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]
LUNCH_OPTIONS = ["standard", "free/reduced"]
PREP_OPTIONS = ["none", "completed"]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            # Collect form data
            data = {
                "gender": request.form.get("gender"),
                "race/ethnicity": request.form.get("race"),
                "parental level of education": request.form.get("education"),
                "lunch": request.form.get("lunch"),
                "test preparation course": request.form.get("prep"),
                "reading score": float(request.form.get("reading_score")),
                "writing score": float(request.form.get("writing_score")),
            }

            # Basic validation
            if not (0 <= data["reading score"] <= 100) or not (0 <= data["writing score"] <= 100):
                raise ValueError("Reading and Writing scores must be between 0 and 100.")

            # Create DataFrame with the same column order used during training
            input_df = pd.DataFrame([data])

            # Predict
            pred = model.predict(input_df)[0]
            # Clip to realistic range
            pred = max(0, min(100, pred))
            prediction = round(pred, 1)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        gender_options=GENDER_OPTIONS,
        race_options=RACE_OPTIONS,
        education_options=EDUCATION_OPTIONS,
        lunch_options=LUNCH_OPTIONS,
        prep_options=PREP_OPTIONS,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
