
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create visualizations folder if needed
os.makedirs("visualizations", exist_ok=True)

# Store the results from our three models
results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [1.65, 1.36, 1.16],
    "MSE": [5.66, 6.09, 3.80],
    "RMSE": [2.38, 2.47, 1.95],
    "R2 Score": [0.72, 0.70, 0.81]
})

print("========== MODEL COMPARISON ==========")
print(results.to_string(index=False))

# Save comparison results
results.to_csv("model_comparison_results.csv", index=False)

# Plot 1: MAE comparison
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["MAE"])
plt.title("Mean Absolute Error Comparison")
plt.ylabel("MAE (Lower is Better)")
plt.tight_layout()
plt.savefig("visualizations/mae_comparison.png")
plt.close()

# Plot 2: R2 score comparison
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["R2 Score"])
plt.title("R2 Score Comparison")
plt.ylabel("R2 Score (Higher is Better)")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("visualizations/r2_comparison.png")
plt.close()

print("\nComparison CSV saved successfully!")
print("Comparison graphs saved successfully!")

print("\nBest Model: Random Forest")
