
import pandas as pd
import joblib
import os

print("========== MODEL VERIFICATION ==========")

# Check whether saved model files exist
regressor_path = "models/random_forest_regressor.pkl"
classifier_path = "models/random_forest_classifier.pkl"

if not os.path.exists(regressor_path):
    raise FileNotFoundError("Regression model not found!")

if not os.path.exists(classifier_path):
    raise FileNotFoundError("Classification model not found!")

# Load saved models
regression_model = joblib.load(regressor_path)
classification_model = joblib.load(classifier_path)

print("\nBoth saved models loaded successfully!")

# Load dataset and prepare one sample
df = pd.read_csv("dataset/student-mat.csv", sep=";")
sample = df.drop(columns=["G3"]).iloc[[0]]

# Make predictions
predicted_grade = regression_model.predict(sample)[0]
predicted_class = classification_model.predict(sample)[0]
pass_probability = classification_model.predict_proba(sample)[0][1]

print("\n========== SAMPLE PREDICTION ==========")
print("Predicted Final Grade:", round(predicted_grade, 2))
print("Predicted Result:", "PASS" if predicted_class == 1 else "FAIL")
print("Pass Probability:", round(pass_probability * 100, 2), "%")

print("\nBoth models passed the basic verification test!")
