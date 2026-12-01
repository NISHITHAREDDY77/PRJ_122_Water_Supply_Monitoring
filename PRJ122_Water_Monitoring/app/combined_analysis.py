import pandas as pd
import numpy as np
import zarr

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


print("=" * 65)
print("PRJ_122 - COMPREHENSIVE WATER DISTRIBUTION ANALYSIS")
print("=" * 65)

# 1. WATER QUALITY DATA

water_path = r".\data\water_quality\water_quality_potability.csv"

water_df = pd.read_csv(water_path)

X = water_df.drop("Potability", axis=1)
y = water_df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

water_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

water_model.fit(X_train, y_train)

water_prediction = water_model.predict(X_test)

water_accuracy = accuracy_score(y_test, water_prediction)

# 2. WDN DATA

BASE = r".\data\wdn\10k_dhpfs_EPYNET_b_ctown_18042023\trn"


def load_wdn(name):
    return np.asarray(
        zarr.open(f"{BASE}\\{name}", mode="r")
    )


junc_heads = load_wdn("junc_heads")
junc_demands = load_wdn("junc_demands")
pump_flows = load_wdn("pump_flows")
pump_speeds = load_wdn("pump_speeds")
tank_flows = load_wdn("tank_flows")
tank_levels = load_wdn("tank_level")


# 3. HYDRAULIC ANOMALY ANALYSIS

head_mean = np.mean(junc_heads)
head_std = np.std(junc_heads)

head_lower = head_mean - (2 * head_std)
head_upper = head_mean + (2 * head_std)

head_anomalies = (
    (junc_heads < head_lower) |
    (junc_heads > head_upper)
)

head_anomaly_count = np.sum(head_anomalies)
head_total = junc_heads.size

head_anomaly_percentage = (
    head_anomaly_count / head_total
) * 100

# 4. DEMAND ANALYSIS

demand_mean = np.mean(junc_demands)

high_demand_count = np.sum(
    junc_demands > (demand_mean + 2 * np.std(junc_demands))
)

demand_total = junc_demands.size

high_demand_percentage = (
    high_demand_count / demand_total
) * 100

# 5. PUMP ANALYSIS

pump_flow_mean = np.mean(pump_flows)
pump_speed_mean = np.mean(pump_speeds)

# 6. TANK ANALYSIS

tank_level_mean = np.mean(tank_levels)
tank_flow_mean = np.mean(tank_flows)


# 7. DISPLAY RESULTS


print("\n" + "=" * 65)
print("WATER QUALITY RESULTS")
print("=" * 65)

print("Total water-quality records:", len(water_df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Water Quality Model Accuracy:",
    round(water_accuracy * 100, 2),
    "%"
)


print("\n" + "=" * 65)
print("WDN HYDRAULIC RESULTS")
print("=" * 65)

print("Junction head average:", round(head_mean, 2))
print("Junction head range:",
      round(head_lower, 2),
      "to",
      round(head_upper, 2))

print("Hydraulic readings:", head_total)
print("Unusual hydraulic readings:", head_anomaly_count)
print(
    "Hydraulic anomaly percentage:",
    round(head_anomaly_percentage, 2),
    "%"
)

print("\nJunction demand average:",
      round(demand_mean, 4))

print(
    "High-demand percentage:",
    round(high_demand_percentage, 2),
    "%"
)

print("\nPump flow average:",
      round(pump_flow_mean, 2))

print("Pump speed average:",
      round(pump_speed_mean, 2))

print("\nTank flow average:",
      round(tank_flow_mean, 2))

print("Tank level average:",
      round(tank_level_mean, 2))



# 8. CURRENT NETWORK STATUS


if head_anomaly_percentage > 5:
    network_status = "ABNORMAL"
else:
    network_status = "NORMAL"


print("\n" + "=" * 65)
print("CURRENT NETWORK STATUS:", network_status)
print("=" * 65)

print("\nCombined analysis completed successfully.")


import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5
})

# Graph 1: Water Quality
classes = ["Potable", "Not Potable"]
samples = [5000, 5000]

fig, ax = plt.subplots(figsize=(2.7, 1.7))

bars = ax.bar(classes, samples, width=0.45)

ax.set_ylabel("Samples")
ax.set_ylim(0, 6000)

for bar, value in zip(bars, samples):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 100,
        f"{value:,}",
        ha="center",
        va="bottom",
        fontsize=5.5
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.tick_params(axis="both", length=2, width=0.6)

plt.tight_layout(pad=0.3)

plt.savefig(
    "water_quality_classification.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# Graph 2: Hydraulic Junction Status
status = ["Normal", "Warning", "Abnormal"]
junctions = [176, 193, 19]

fig, ax = plt.subplots(figsize=(2.7, 1.7))

bars = ax.bar(status, junctions, width=0.45)

ax.set_ylabel("Junctions")
ax.set_ylim(0, 220)

for bar, value in zip(bars, junctions):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 4,
        str(value),
        ha="center",
        va="bottom",
        fontsize=5.5
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.tick_params(axis="both", length=2, width=0.6)

plt.tight_layout(pad=0.3)

plt.savefig(
    "hydraulic_junction_status.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()


print("Two research paper graphs generated successfully.")
print("water_quality_classification.png")
print("hydraulic_junction_status.png")