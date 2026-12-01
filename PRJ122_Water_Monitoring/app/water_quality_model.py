import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load water quality dataset

DATA_PATH = r".\data\water_quality\water_quality_potability.csv"

df = pd.read_csv(DATA_PATH)


print("\nDataset shape:", df.shape)

print("=" * 60)
print("PRJ_122 WATER QUALITY ANALYSIS")
print("=" * 60)

# Separate input and target

X = df.drop("Potability", axis=1)
y = df["Potability"]


print("\nInput features:")
print(X.columns.tolist())

print("\nTarget:")
print("Potability")

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Train Random Forest model

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("WATER QUALITY MODEL RESULTS")
print("=" * 60)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Potable", "Potable"]
))


print("\nWater quality model completed successfully.")



import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5
})

# Results from the water-quality analysis
categories = [
    "Accuracy",
    "Safe",
    "Medium Risk",
    "High Risk"
]

values = [84.70, 47.00, 5.25, 47.75]

fig, ax = plt.subplots(figsize=(2.7, 1.7))

bars = ax.bar(categories, values, width=0.45)

ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 100)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=5.5
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.tick_params(axis="both", length=2, width=0.6)

plt.tight_layout(pad=0.3)

plt.savefig(
    "water_quality_results.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()

print("Water quality graph saved as water_quality_results.png")









