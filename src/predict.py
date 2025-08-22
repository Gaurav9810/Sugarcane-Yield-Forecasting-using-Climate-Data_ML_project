import sys
import json
import joblib
import numpy as np

# Check if JSON argument is passed
if len(sys.argv) < 2:
    print("Usage: python src/predict.py '<json_input>'")
    sys.exit(1)

# Load input JSON
try:
    input_data = json.loads(sys.argv[1])
except json.JSONDecodeError:
    print("❌ Error: Invalid JSON format. Make sure you escape quotes properly.")
    sys.exit(1)

# Load model
model = joblib.load("models/model.joblib")

# Load feature names
with open("models/features.json", "r") as f:
    feature_names = json.load(f)

# Convert input data to correct order
features_list = [input_data.get(feat, 0) for feat in feature_names]
features_array = np.array(features_list).reshape(1, -1)

# Predict
prediction = model.predict(features_array)[0]

print(f"✅ Predicted Sugarcane Yield: {prediction:.2f} tonnes")

