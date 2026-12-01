import pandas as pd
from pathlib import Path

BASE = Path(r"C:\Users\gurug\Downloads\PRJ122_Water_Monitoring")
DATA_DIR = BASE / "data" / "fault_disturbance"
OUTPUT_DIR = BASE / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load processed fault data
leakage = pd.read_csv(DATA_DIR / "leakage_analysis.csv")
blockage = pd.read_csv(DATA_DIR / "blockage_analysis.csv")


def mean_value(data, column):
    if column in data.columns:
        return float(data[column].mean())
    return None


# Leakage indicators
leakage_pressure = mean_value(
    leakage, "test_rig.control_valve_pressure"
)

leakage_flow = mean_value(
    leakage, "test_rig.leakage_volume_flow"
)

leakage_opening = mean_value(
    leakage, "test_rig.leakage_valve_opening"
)


# Blockage indicators
blockage_pressure_1 = mean_value(
    blockage, "test_rig.pump_1_pressure"
)

blockage_pressure_2 = mean_value(
    blockage, "test_rig.pump_2_pressure"
)

blockage_flow_1 = mean_value(
    blockage, "test_rig.consumer_1_volume_flow"
)

blockage_flow_2 = mean_value(
    blockage, "test_rig.consumer_2_volume_flow"
)


# Create professional summary
results = pd.DataFrame([
    ["Leakage", leakage_flow, "Leakage flow"],
    ["Leakage", leakage_pressure, "Control valve pressure"],
    ["Leakage", leakage_opening, "Leakage valve opening"],
    ["Blockage", blockage_pressure_1, "Pump 1 pressure"],
    ["Blockage", blockage_pressure_2, "Pump 2 pressure"],
    ["Blockage", blockage_flow_1, "Consumer 1 flow"],
    ["Blockage", blockage_flow_2, "Consumer 2 flow"],
], columns=["Fault Type", "Value", "Indicator"])


output_file = OUTPUT_DIR / "fault_analysis_results.csv"
results.to_csv(output_file, index=False)

print("FAULT ANALYSIS COMPLETED")
print("Leakage readings:", len(leakage))
print("Blockage readings:", len(blockage))
print("Output:", output_file)