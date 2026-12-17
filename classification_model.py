
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

print("========== PASS/FAIL CLASSIFICATION ==========")

# 1. Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 2. Create pass/fail target
# 1 = Pass, 0 = Fail
y = (df["G3"] >= 10).astype(int)

# 3. Select input features
X = df.drop("G3", axis=1)

# 4. Encode categorical features
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Create and train classifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nClassification model trained successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 8. Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n========== CLASSIFICATION RESULTS ==========")
print("Accuracy:", round(accuracy, 2))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"],
    zero_division=0
))

# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)
plt.title("Student Pass/Fail Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("visualizations/confusion_matrix.png")
plt.close()

# 10. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Student Classification")
plt.legend()
plt.tight_layout()
plt.savefig("visualizations/roc_curve.png")
plt.close()

print("\nROC AUC Score:", round(auc_score, 2))

print("\nConfusion matrix saved successfully!")
print("ROC curve saved successfully!")
print("\nClassification completed successfully!")
