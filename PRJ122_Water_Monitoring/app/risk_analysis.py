import pandas as pd
import numpy as np
import zarr


print("=" * 65)
print("PRJ_122 - WATER DISTRIBUTION RISK ANALYSIS")
print("=" * 65)


# 1. LOAD WATER QUALITY DATA

water_path = r".\data\water_quality\water_quality_potability.csv"

water_df = pd.read_csv(water_path)

not_potable_count = (water_df["Potability"] == 0).sum()
total_water_records = len(water_df)

not_potable_percentage = (
    not_potable_count / total_water_records
) * 100


# 2. LOAD WDN DATA

BASE = r".\data\wdn\10k_dhpfs_EPYNET_b_ctown_18042023\trn"


def load_wdn(name):
    return np.asarray(
        zarr.open(f"{BASE}\\{name}", mode="r")
    )


junc_heads = load_wdn("junc_heads")
junc_demands = load_wdn("junc_demands")


# 3. HYDRAULIC ANOMALY

head_mean = np.mean(junc_heads)
head_std = np.std(junc_heads)

lower_limit = head_mean - (2 * head_std)
upper_limit = head_mean + (2 * head_std)

head_anomalies = (
    (junc_heads < lower_limit) |
    (junc_heads > upper_limit)
)

head_anomaly_percentage = (
    np.sum(head_anomalies) / junc_heads.size
) * 100


# 4. DEMAND ANOMALY

demand_mean = np.mean(junc_demands)
demand_std = np.std(junc_demands)

high_demand = junc_demands > (
    demand_mean + 2 * demand_std
)

demand_anomaly_percentage = (
    np.sum(high_demand) / junc_demands.size
) * 100


# 5. RISK SCORE

risk_score = 0

# Water quality contribution
if not_potable_percentage > 50:
    risk_score += 2
elif not_potable_percentage > 25:
    risk_score += 1

# Hydraulic contribution
if head_anomaly_percentage > 5:
    risk_score += 2
elif head_anomaly_percentage > 2:
    risk_score += 1

# Demand contribution
if demand_anomaly_percentage > 5:
    risk_score += 2
elif demand_anomaly_percentage > 2:
    risk_score += 1


# 6. FINAL RISK STATUS

if risk_score >= 4:
    overall_status = "HIGH RISK"
elif risk_score >= 2:
    overall_status = "MEDIUM RISK"
else:
    overall_status = "LOW RISK"


# 7. DISPLAY RESULTS

print("\n" + "=" * 65)
print("WATER QUALITY")
print("=" * 65)

print("Total records:", total_water_records)
print("Not potable records:", not_potable_count)
print(
    "Not potable percentage:",
    round(not_potable_percentage, 2),
    "%"
)


print("\n" + "=" * 65)
print("HYDRAULIC ANALYSIS")
print("=" * 65)

print(
    "Hydraulic anomaly:",
    round(head_anomaly_percentage, 2),
    "%"
)

print(
    "Demand anomaly:",
    round(demand_anomaly_percentage, 2),
    "%"
)


print("\n" + "=" * 65)
print("OVERALL RISK")
print("=" * 65)

print("Risk Score:", risk_score)
print("Overall Status:", overall_status)

print("\nRisk analysis completed successfully.")