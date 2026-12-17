
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("========== RANDOM FOREST REGRESSION MODEL ==========")

# 1. Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 2. Separate features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# 3. Encode categorical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 6. Train model
model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# 9. Display sample predictions
results = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": y_pred.round(2)
})

print("\n========== SAMPLE PREDICTIONS ==========")
print(results.head(10))

print("\nRandom Forest evaluation completed!")
