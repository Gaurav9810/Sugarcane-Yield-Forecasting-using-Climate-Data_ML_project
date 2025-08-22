import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json

# Load data
data = pd.read_csv("data/sugarcane_dataset.csv")

# Encode categorical 'district'
data_encoded = pd.get_dummies(data, columns=["district"], drop_first=True)
X = data_encoded.drop("yield_tonnes", axis=1)
y = data_encoded["yield_tonnes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/model.joblib")

# Evaluate
y_pred = model.predict(X_test)
metrics = {
    "MAE": mean_absolute_error(y_test, y_pred),
    "RMSE": mean_squared_error(y_test, y_pred, squared=False),
    "R2": r2_score(y_test, y_pred)
}

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Model trained and saved. Metrics:", metrics)

# Save feature names
with open("models/features.json", "w") as f:
    json.dump(X.columns.tolist(), f)
