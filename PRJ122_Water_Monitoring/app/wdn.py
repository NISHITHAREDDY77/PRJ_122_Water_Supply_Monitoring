import zarr
import pandas as pd
from pathlib import Path

# WDN training dataset
input_path = Path(
    r"data\wdn\10k_dhpfs_EPYNET_b_ctown_18042023\trn"
)

# Output folder
output_path = Path(
    r"data\wdn\10k_dhpfs_EPYNET_b_ctown_18042023\csv"
)

output_path.mkdir(parents=True, exist_ok=True)

# Open Zarr dataset
root = zarr.open(input_path, mode="r")

print("Available arrays:")
for name in root.array_keys():
    print(" -", name)

# Convert each array to CSV
for name in root.array_keys():

    print(f"\nConverting {name}...")

    data = root[name][...]

    print("Shape:", data.shape)

    # Convert array to DataFrame
    df = pd.DataFrame(data)

    # Add sample number
    df.insert(0, "sample_id", range(1, len(df) + 1))

    # Output filename
    output_file = output_path / f"{name}.csv"

    # Save CSV
    df.to_csv(output_file, index=False)

    print("Saved:", output_file)

print("\n===================================")
print("WDN CSV CONVERSION COMPLETED")
print("===================================")