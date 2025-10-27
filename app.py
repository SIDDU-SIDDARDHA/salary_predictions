from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained ML model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route (for AJAX call from frontend)
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Get input values
        experience = float(data["experience"])
        test_score = float(data["test_score"])
        interview_score = float(data["interview_score"])

        # Prepare input features
        input_features = np.array([[experience, test_score, interview_score]])

        # Predict salary
        prediction = model.predict(input_features)[0]
        predicted_salary = round(prediction, 2)

        return jsonify({"predicted_salary": predicted_salary})

    except Exception as e:
        return jsonify({"error": str(e)})

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
