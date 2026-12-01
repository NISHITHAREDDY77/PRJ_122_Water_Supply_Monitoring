import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\gurug\Downloads\PRJ122_Water_Monitoring"

DATA_FILE = os.path.join(
    BASE_DIR,
    "data",
    "water_quality",
    "water_quality_potability.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

TARGET = "Potability"

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("WATER QUALITY MODEL COMPARISON AND TUNING")
print("=" * 70)

print("\nLoading dataset...")
df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

# Keep only required columns
df = df[FEATURES + [TARGET]].copy()

# Remove rows with missing values
df = df.dropna()

X = df[FEATURES]
y = df[TARGET]

print(f"Rows after cleaning: {len(df)}")
print(f"Features: {len(FEATURES)}")

print("\nTarget distribution:")
print(y.value_counts())

# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain samples:", len(X_train))
print("Test samples :", len(X_test))

# ============================================================
# BASE MODELS
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=42
    )
}

# ============================================================
# BASE MODEL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("BASE MODEL COMPARISON")
print("=" * 70)

base_results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    base_results.append({
        "Model": name,
        "Stage": "Base",
        "Accuracy": accuracy
    })

    print(f"{name} Accuracy: {accuracy * 100:.2f}%")

# ============================================================
# DISPLAY BASE RESULTS
# ============================================================

base_df = pd.DataFrame(base_results)
base_df = base_df.sort_values("Accuracy", ascending=False)

print("\nBase model results:")
print(base_df.to_string(index=False))

# ============================================================
# HYPERPARAMETER SEARCH
# ============================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING")
print("=" * 70)

param_grids = {

    "Random Forest": {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [None, 10, 15, 20, 25, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None]
    },

    "Extra Trees": {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [None, 10, 15, 20, 25, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None]
    },

    "Gradient Boosting": {
        "n_estimators": [100, 150, 200, 300],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4, 5],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },

    "HistGradientBoosting": {
        "max_iter": [100, 150, 200, 300],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [10, 20, 30]
    }
}

# ============================================================
# TUNE TOP 3 BASE MODELS
# ============================================================

top_models = base_df.head(3)["Model"].tolist()

print("\nModels selected for tuning:")
for model_name in top_models:
    print("-", model_name)

tuned_results = []

best_model = None
best_model_name = None
best_accuracy = 0

for model_name in top_models:

    print("\n" + "-" * 70)
    print(f"Tuning: {model_name}")
    print("-" * 70)

    model = models[model_name]
    params = param_grids[model_name]

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=20,
        cv=5,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    tuned_model = search.best_estimator_

    predictions = tuned_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    tuned_results.append({
        "Model": model_name,
        "Stage": "Tuned",
        "Accuracy": accuracy
    })

    print(f"\nBest parameters for {model_name}:")
    print(search.best_params_)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Not Potable", "Potable"]
        )
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = tuned_model
        best_model_name = model_name

# ============================================================
# COMBINE RESULTS
# ============================================================

all_results = pd.concat(
    [
        base_df,
        pd.DataFrame(tuned_results)
    ],
    ignore_index=True
)

all_results = all_results.sort_values(
    "Accuracy",
    ascending=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    all_results.to_string(
        index=False,
        formatters={
            "Accuracy": lambda x: f"{x * 100:.2f}%"
        }
    )
)

# ============================================================
# SAVE RESULTS
# ============================================================

results_file = os.path.join(
    OUTPUT_DIR,
    "model_comparison_results.csv"
)

all_results.to_csv(
    results_file,
    index=False
)

# ============================================================
# SAVE BEST MODEL
# ============================================================

model_file = os.path.join(
    MODEL_DIR,
    "best_water_quality_model.pkl"
)

joblib.dump(
    best_model,
    model_file
)

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_importance_file = os.path.join(
    OUTPUT_DIR,
    "feature_importance.csv"
)

if hasattr(best_model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": best_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        feature_importance_file,
        index=False
    )

    print("\nFeature importance:")
    print(importance_df.to_string(index=False))

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL")
print("=" * 70)

print(f"Selected model : {best_model_name}")
print(f"Test accuracy  : {best_accuracy * 100:.2f}%")

print("\nSaved files:")
print(results_file)
print(model_file)

if os.path.exists(feature_importance_file):
    print(feature_importance_file)

print("\nModel comparison completed successfully.")
print("=" * 70)