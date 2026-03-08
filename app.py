from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
MODEL_PATH = "model.pkl"
model = joblib.load(MODEL_PATH)

@app.route("/")
def home():
    return render_template("index.html")  # render HTML page

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get features from form
        features = [
            float(request.form.get("Pregnancies")),
            float(request.form.get("Glucose")),
            float(request.form.get("BloodPressure")),
            float(request.form.get("SkinThickness")),
            float(request.form.get("Insulin")),
            float(request.form.get("BMI")),
            float(request.form.get("DiabetesPedigreeFunction")),
            float(request.form.get("Age"))
        ]
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0][1]
        return render_template("index.html", prediction=prediction, probability=round(probability, 2))
    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)