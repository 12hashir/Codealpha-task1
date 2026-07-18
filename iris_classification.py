"""
TASK 1: Iris Flower Classification
------------------------------------
Trains a machine learning model (Random Forest) to classify Iris flowers
into setosa, versicolor, or virginica based on sepal/petal measurements.

Steps covered:
1. Load the dataset (Iris.csv)
2. Explore the data
3. Split into train/test sets
4. Train a Scikit-learn classifier
5. Evaluate accuracy & performance (confusion matrix, classification report)
6. Visualize results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ---------------------------------------------------------
# 1. LOAD THE DATASET
# ---------------------------------------------------------
df = pd.read_csv("Iris.csv")

# Drop the Id column - it's just a row index, not useful for prediction
df = df.drop(columns=["Id"])

print("First 5 rows of the dataset:")
print(df.head(), "\n")

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["Species"].value_counts(), "\n")

# ---------------------------------------------------------
# 2. PREPARE FEATURES (X) AND TARGET (y)
# ---------------------------------------------------------
X = df.drop(columns=["Species"])   # measurements: sepal/petal length & width
y = df["Species"]                  # target: species name

# Encode species labels (setosa=0, versicolor=1, virginica=2) - some models need this
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("Species classes:", list(le.classes_), "\n")

# ---------------------------------------------------------
# 3. TRAIN/TEST SPLIT
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}\n")

# ---------------------------------------------------------
# 4. TRAIN THE MODEL
# ---------------------------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. EVALUATE THE MODEL
# ---------------------------------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm, "\n")

# Feature importance - which measurements matter most for classification
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Feature Importances:")
print(importances, "\n")

# ---------------------------------------------------------
# 6. VISUALIZATIONS
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Confusion matrix heatmap
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title(f"Confusion Matrix (Accuracy: {accuracy*100:.1f}%)")

# Feature importance bar chart
importances.plot(kind="barh", ax=axes[1], color="teal")
axes[1].set_title("Feature Importance")
axes[1].set_xlabel("Importance Score")
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig("iris_results.png", dpi=150)
print("Saved visualization to iris_results.png")

# ---------------------------------------------------------
# 7. TEST WITH A NEW SAMPLE (DEMO PREDICTION)
# ---------------------------------------------------------
sample = pd.DataFrame(
    [[5.8, 2.7, 4.1, 1.0]],
    columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
)
prediction = model.predict(sample)
predicted_species = le.inverse_transform(prediction)[0]
print(f"\nSample prediction for {sample.values.tolist()[0]}: {predicted_species}")
