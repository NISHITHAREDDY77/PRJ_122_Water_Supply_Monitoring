import h5py
import pandas as pd
from pathlib import Path

BASE = Path(r"C:\Users\gurug\Downloads\PRJ122_Water_Monitoring")
DATA_DIR = BASE / "data" / "fault_disturbance"

def read_hdf5(filename):
    path = DATA_DIR / filename

    with h5py.File(path, "r") as f:
        timestamp = [x for x in f.keys() if x != "models"][0]
        dataset = f[timestamp]["simulation_results"]["time_series"]
        return pd.DataFrame.from_records(dataset[:])

print("Reading leakage data...")
leakage = read_hdf5("pid_decentral_leakage_system_1_step_50pc.hdf5")

leakage_cols = [
    "test_rig.leakage_valve_opening",
    "test_rig.leakage_volume_flow",
    "test_rig.control_valve_pressure",
    "test_rig.pump_1_pressure",
    "test_rig.pump_2_pressure",
    "test_rig.tank_1_pressure",
    "test_rig.tank_2_pressure"
]

leakage_cols = [c for c in leakage_cols if c in leakage.columns]
leakage_out = leakage[leakage_cols].copy()
leakage_out.insert(0, "sample", range(1, len(leakage_out) + 1))
leakage_out.to_csv(DATA_DIR / "leakage_analysis.csv", index=False)

print("Leakage CSV created:", len(leakage_out), "rows")

print("Reading blockage data...")
blockage = read_hdf5(
    "pid_decentral_blockage_triangle_system_1_system_2_amp_90pc_dur_30s.hdf5"
)

blockage_cols = [
    "test_rig.control_valve_1_opening",
    "test_rig.control_valve_2_opening",
    "test_rig.consumer_1_volume_flow",
    "test_rig.consumer_2_volume_flow",
    "test_rig.pump_1_pressure",
    "test_rig.pump_2_pressure",
    "test_rig.tank_1_pressure",
    "test_rig.tank_2_pressure"
]

blockage_cols = [c for c in blockage_cols if c in blockage.columns]
blockage_out = blockage[blockage_cols].copy()
blockage_out.insert(0, "sample", range(1, len(blockage_out) + 1))
blockage_out.to_csv(DATA_DIR / "blockage_analysis.csv", index=False)

print("Blockage CSV created:", len(blockage_out), "rows")
print("DONE")
