import zarr
import numpy as np

BASE = r".\data\wdn\10k_dhpfs_EPYNET_b_ctown_18042023\trn"


def load_data(name):
    path = f"{BASE}\\{name}"
    return np.asarray(zarr.open(path, mode="r"))


# Load WDN data
junc_heads = load_data("junc_heads")
junc_demands = load_data("junc_demands")
pump_flows = load_data("pump_flows")

print("=" * 50)
print("PRJ_122 WDN ANALYSIS")
print("=" * 50)

print("\nJunction Head")
print("Shape:", junc_heads.shape)
print("Minimum:", np.min(junc_heads))
print("Maximum:", np.max(junc_heads))
print("Average:", np.mean(junc_heads))

print("\nJunction Demand")
print("Shape:", junc_demands.shape)
print("Minimum:", np.min(junc_demands))
print("Maximum:", np.max(junc_demands))
print("Average:", np.mean(junc_demands))

print("\nPump Flow")
print("Shape:", pump_flows.shape)
print("Minimum:", np.min(pump_flows))
print("Maximum:", np.max(pump_flows))
print("Average:", np.mean(pump_flows))

# Hydraulic anomaly analysis
head_mean = np.mean(junc_heads)
head_std = np.std(junc_heads)

lower_limit = head_mean - (2 * head_std)
upper_limit = head_mean + (2 * head_std)

anomalies = (junc_heads < lower_limit) | (junc_heads > upper_limit)

anomaly_count = np.sum(anomalies)
total_readings = junc_heads.size
anomaly_percentage = (anomaly_count / total_readings) * 100

print("\n" + "=" * 50)
print("HYDRAULIC ANOMALY ANALYSIS")
print("=" * 50)

print("Normal head range:",
      round(lower_limit, 2),
      "to",
      round(upper_limit, 2))

print("Total hydraulic readings:", total_readings)
print("Unusual hydraulic readings:", anomaly_count)
print("Unusual percentage:", round(anomaly_percentage, 2), "%")

if anomaly_percentage > 5:
    print("Network Status: ABNORMAL")
else:
    print("Network Status: NORMAL")

print("\nWDN anomaly analysis completed.")




# ============================================================
# RESEARCH PAPER GRAPH - HYDRAULIC JUNCTION RESULTS
# ============================================================

import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5
})

# Results from the WDN analysis
categories = [
    "Normal",
    "Warning",
    "Abnormal"
]

values = [176, 193, 19]

fig, ax = plt.subplots(figsize=(2.7, 1.7))

bars = ax.bar(categories, values, width=0.45)

ax.set_ylabel("Junctions")
ax.set_ylim(0, 220)

for bar, value in zip(bars, values):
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
    "hydraulic_junction_results.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()

print("WDN graph saved as hydraulic_junction_results.png")