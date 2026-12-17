
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

print("========== SAVING MACHINE LEARNING MODELS ==========")

# 1. Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 2. Separate features and target
X = df.drop("G3", axis=1)
y_regression = df["G3"]
y_classification = (df["G3"] >= 10).astype(int)

# 3. Identify categorical and numerical columns
categorical_features = X.select_dtypes(include=["object", "str"]).columns.tolist()
numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

# 4. Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", SimpleImputer(strategy="median"), numerical_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ]
)

# 5. Split dataset
X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_regression, test_size=0.20, random_state=42
)

_, _, y_class_train, _ = train_test_split(
    X, y_classification, test_size=0.20, random_state=42
)

# 6. Create regression pipeline
regression_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# 7. Train regression model
regression_model.fit(X_train, y_reg_train)

# 8. Create classification pipeline
classification_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# 9. Train classification model
classification_model.fit(X_train, y_class_train)

# 10. Create models folder
os.makedirs("models", exist_ok=True)

# 11. Save models
joblib.dump(regression_model, "models/random_forest_regressor.pkl")
joblib.dump(classification_model, "models/random_forest_classifier.pkl")

print("\nRegression model saved successfully!")
print("Classification model saved successfully!")

print("\nModels saved inside the models folder.")
print("\nModel saving completed!")
