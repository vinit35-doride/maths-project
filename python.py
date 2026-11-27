import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Load the Kaggle dataset
df = pd.read_csv("Social_Network_Ads.csv")
print(f"Dataset Loaded Successfully! Shape: {df.shape}")
print(df.head(), "\n")

# 2. Preprocessing & Encoding
df = df.drop("User ID", axis=1)
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

X = df[["Gender", "Age", "EstimatedSalary"]].values
y = df["Purchased"].values

# 3. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}\n")

# 4. Feature Scaling (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Classification Models
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

accuracies = {}
predictions = {}

print("--- Model Accuracy Comparison ---")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred) * 100
    accuracies[name] = acc
    predictions[name] = y_pred
    print(f"{name:<22}: {acc:.2f}%")

# 6. Detailed Evaluation of Best Model (Random Forest)
best_preds = predictions["Random Forest"]
print("\n--- Detailed Classification Report (Random Forest) ---")
print(classification_report(y_test, best_preds, target_names=["Not Purchased (0)", "Purchased (1)"]))

# 7. Sample Individual Customer Prediction
# Example: Female (0), Age 42, Estimated Salary 105,000
sample_customer = scaler.transform([[0, 42, 105000]])
sample_pred = models["Random Forest"].predict(sample_customer)[0]
result_text = "Will Purchase (1)" if sample_pred == 1 else "Will Not Purchase (0)"
print(f"Sample Prediction [Female, Age 42, Salary 105000] -> {result_text}")

# 8. Plot Accuracy Comparison & Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Bar chart of model accuracies
axes[0].bar(accuracies.keys(), accuracies.values(), color=["#4C72B0", "#55A868", "#C44E52"])
axes[0].set_ylim(0, 105)
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_title("Classification Model Accuracy Comparison")
for idx, val in enumerate(accuracies.values()):
    axes[0].text(idx, val + 2, f"{val:.2f}%", ha="center", fontweight="bold")

# Confusion Matrix for Random Forest
cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Purchased", "Purchased"])
disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].set_title("Confusion Matrix (Random Forest)")

plt.tight_layout()
plt.savefig("purchase_prediction_results.png", dpi=150)
plt.show()