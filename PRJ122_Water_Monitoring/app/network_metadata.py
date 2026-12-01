# ================================================================
# PRJ_122 - NETWORK ASSET METADATA & INSPECTION ANALYSIS
# ================================================================

import os
import sys
import numpy as np
import pandas as pd

try:
    import zarr
except ImportError:
    print("ERROR: zarr is not installed.")
    print("Run: pip install zarr")
    sys.exit(1)


# ================================================================
# PATHS
# ================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WDN_DIR = os.path.join(
    BASE_DIR,
    "data",
    "wdn",
    "10k_dhpfs_EPYNET_b_ctown_18042023"
)

TRN_DIR = os.path.join(WDN_DIR, "trn")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# CONFIGURATION
# ================================================================

STD_LIMIT = 2.0


# ================================================================
# LOAD ZARR DATA
# ================================================================

def load_zarr_array(folder_path, dataset_name):

    path = os.path.join(folder_path, dataset_name)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    try:
        data = zarr.open(path, mode="r")
        return np.asarray(data, dtype=float)

    except Exception as exc:
        raise RuntimeError(
            f"Could not load {dataset_name}: {exc}"
        )


# ================================================================
# CALCULATE ASSET STATISTICS
# ================================================================

def calculate_asset_statistics(data, asset_type, parameter):

    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError(
            f"{parameter} data must be 2-dimensional. "
            f"Received shape: {data.shape}"
        )

    total_observations, number_of_assets = data.shape

    overall_mean = np.nanmean(data)
    overall_std = np.nanstd(data)

    lower_limit = overall_mean - STD_LIMIT * overall_std
    upper_limit = overall_mean + STD_LIMIT * overall_std

    records = []

    for asset_index in range(number_of_assets):

        values = data[:, asset_index]

        valid_values = values[np.isfinite(values)]

        if len(valid_values) == 0:
            continue

        asset_mean = float(np.mean(valid_values))
        asset_min = float(np.min(valid_values))
        asset_max = float(np.max(valid_values))
        asset_std = float(np.std(valid_values))

        unusual_mask = (
            (valid_values < lower_limit) |
            (valid_values > upper_limit)
        )

        unusual_count = int(np.sum(unusual_mask))

        valid_count = len(valid_values)

        anomaly_percentage = (
            unusual_count / valid_count * 100
            if valid_count > 0
            else 0.0
        )

        if anomaly_percentage <= 5:
            status = "NORMAL"
        elif anomaly_percentage <= 10:
            status = "WARNING"
        else:
            status = "ABNORMAL"

        asset_id = f"{asset_type.upper()}-{asset_index + 1:03d}"

        records.append({
            "Asset_ID": asset_id,
            "Asset_Type": asset_type,
            "Asset_Index": asset_index + 1,
            "Parameter": parameter,
            "Dataset": "C-Town WDN Training Dataset",
            "Historical_Observations": valid_count,
            "Average_Value": round(asset_mean, 6),
            "Minimum_Value": round(asset_min, 6),
            "Maximum_Value": round(asset_max, 6),
            "Standard_Deviation": round(asset_std, 6),
            "Unusual_Observations": unusual_count,
            "Anomaly_Percentage": round(anomaly_percentage, 4),
            "Configured_Lower_Limit": round(lower_limit, 6),
            "Configured_Upper_Limit": round(upper_limit, 6),
            "Inspection_Status": status,
            "Latitude": "Not Available",
            "Longitude": "Not Available",
            "Pipe_Material": "Not Available",
            "Installation_Year": "Not Available",
            "Asset_Age": "Not Available",
            "Zone": "Not Available",
            "Location_Status": "GIS data not available",
            "Material_Status": "Material data not available",
            "Age_Status": "Installation data not available",
            "Zone_Status": "Zone data not available",
            "Inspection_Remark": (
                "Asset-level hydraulic screening based on "
                "historical C-Town observations. GIS, material, "
                "age and zone attributes require an external "
                "network metadata source."
            )
        })

    return records


# ================================================================
# CREATE ASSET SUMMARY
# ================================================================

def create_asset_summary(asset_metadata):

    if asset_metadata.empty:
        return pd.DataFrame()

    summary_records = []

    for asset_id, group in asset_metadata.groupby("Asset_ID"):

        asset_type = group["Asset_Type"].iloc[0]

        max_anomaly = float(
            group["Anomaly_Percentage"].max()
        )

        if max_anomaly <= 5:
            overall_status = "NORMAL"
        elif max_anomaly <= 10:
            overall_status = "WARNING"
        else:
            overall_status = "ABNORMAL"

        parameters = ", ".join(
            group["Parameter"].astype(str).tolist()
        )

        summary_records.append({
            "Asset_ID": asset_id,
            "Asset_Type": asset_type,
            "Parameters_Analyzed": parameters,
            "Maximum_Anomaly_Percentage": round(
                max_anomaly, 4
            ),
            "Overall_Inspection_Status": overall_status,
            "Latitude": "Not Available",
            "Longitude": "Not Available",
            "Pipe_Material": "Not Available",
            "Installation_Year": "Not Available",
            "Asset_Age": "Not Available",
            "Zone": "Not Available",
            "GIS_Status": "GIS metadata not available"
        })

    return pd.DataFrame(summary_records)


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 78)
    print("PRJ_122 - NETWORK ASSET METADATA & INSPECTION ANALYSIS")
    print("=" * 78)

    print("\nProject directory:")
    print(BASE_DIR)

    print("\nC-Town WDN directory:")
    print(WDN_DIR)

    if not os.path.exists(WDN_DIR):
        print("\nERROR: C-Town WDN directory was not found.")
        sys.exit(1)

    # ------------------------------------------------------------
    # Load datasets
    # ------------------------------------------------------------

    print("\nLoading C-Town network data...")

    junc_demands = load_zarr_array(
        TRN_DIR,
        "junc_demands"
    )

    junc_heads = load_zarr_array(
        TRN_DIR,
        "junc_heads"
    )

    pump_flows = load_zarr_array(
        TRN_DIR,
        "pump_flows"
    )

    pump_speeds = load_zarr_array(
        TRN_DIR,
        "pump_speeds"
    )

    tank_flows = load_zarr_array(
        TRN_DIR,
        "tank_flows"
    )

    tank_level = load_zarr_array(
        TRN_DIR,
        "tank_level"
    )

    print("C-Town WDN data loaded successfully.")

    # ------------------------------------------------------------
    # Asset counts
    # ------------------------------------------------------------

    number_of_junctions = junc_demands.shape[1]
    number_of_pumps = pump_flows.shape[1]
    number_of_tanks = tank_flows.shape[1]

    print("\nNetwork assets:")
    print(f"Junctions : {number_of_junctions}")
    print(f"Pumps     : {number_of_pumps}")
    print(f"Tanks     : {number_of_tanks}")

    # ------------------------------------------------------------
    # Analyze assets
    # ------------------------------------------------------------

    print("\nCreating network asset inspection records...")

    all_records = []

    all_records.extend(
        calculate_asset_statistics(
            junc_demands,
            "Junction",
            "Junction Demand"
        )
    )

    all_records.extend(
        calculate_asset_statistics(
            junc_heads,
            "Junction",
            "Junction Head"
        )
    )

    all_records.extend(
        calculate_asset_statistics(
            pump_flows,
            "Pump",
            "Pump Flow"
        )
    )

    all_records.extend(
        calculate_asset_statistics(
            pump_speeds,
            "Pump",
            "Pump Speed"
        )
    )

    all_records.extend(
        calculate_asset_statistics(
            tank_flows,
            "Tank",
            "Tank Flow"
        )
    )

    all_records.extend(
        calculate_asset_statistics(
            tank_level,
            "Tank",
            "Tank Level"
        )
    )

    asset_metadata = pd.DataFrame(all_records)

    # ------------------------------------------------------------
    # Save detailed metadata
    # ------------------------------------------------------------

    detailed_output = os.path.join(
        OUTPUT_DIR,
        "network_asset_metadata.csv"
    )

    asset_metadata.to_csv(
        detailed_output,
        index=False
    )

    print(
        "\nDetailed metadata saved:"
    )
    print(detailed_output)

    # ------------------------------------------------------------
    # Create summary
    # ------------------------------------------------------------

    print("\nCreating network asset summary...")

    asset_summary = create_asset_summary(
        asset_metadata
    )

    summary_output = os.path.join(
        OUTPUT_DIR,
        "network_asset_summary.csv"
    )

    asset_summary.to_csv(
        summary_output,
        index=False
    )

    print(
        "Network asset summary saved:"
    )
    print(summary_output)

    # ------------------------------------------------------------
    # Create GIS template
    # ------------------------------------------------------------

    print("\nCreating GIS metadata template...")

    gis_template = asset_summary.copy()

    if not gis_template.empty:

        gis_template["Latitude"] = ""
        gis_template["Longitude"] = ""
        gis_template["Pipe_Material"] = ""
        gis_template["Installation_Year"] = ""
        gis_template["Asset_Age"] = ""
        gis_template["Zone"] = ""
        gis_template["GIS_Data_Source"] = ""

    gis_output = os.path.join(
        OUTPUT_DIR,
        "network_gis_metadata_template.csv"
    )

    gis_template.to_csv(
        gis_output,
        index=False
    )

    print(
        "GIS metadata template saved:"
    )
    print(gis_output)

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print("\n" + "=" * 78)
    print("NETWORK METADATA SUMMARY")
    print("=" * 78)

    print(
        f"\nTotal Junctions : {number_of_junctions}"
    )

    print(
        f"Total Pumps     : {number_of_pumps}"
    )

    print(
        f"Total Tanks     : {number_of_tanks}"
    )

    total_assets = (
        number_of_junctions
        + number_of_pumps
        + number_of_tanks
    )

    print(
        f"Total Assets    : {total_assets}"
    )

    print(
        f"\nDetailed Records: {len(asset_metadata)}"
    )

    # ------------------------------------------------------------
    # Status distribution
    # ------------------------------------------------------------

    print("\nInspection Status:")

    status_counts = asset_summary[
        "Overall_Inspection_Status"
    ].value_counts()

    for status, count in status_counts.items():
        print(
            f"{status:<12} : {count}"
        )

    # ------------------------------------------------------------
    # Asset distribution
    # ------------------------------------------------------------

    print("\nAsset Type Distribution:")

    asset_counts = asset_summary[
        "Asset_Type"
    ].value_counts()

    for asset_type, count in asset_counts.items():
        print(
            f"{asset_type:<12} : {count}"
        )

    # ------------------------------------------------------------
    # Highest anomaly assets
    # ------------------------------------------------------------

    print("\nTop Assets Requiring Attention:")

    top_assets = asset_summary.sort_values(
        "Maximum_Anomaly_Percentage",
        ascending=False
    ).head(10)

    for _, row in top_assets.iterrows():

        print(
            f"{row['Asset_ID']:<15}"
            f"{row['Asset_Type']:<12}"
            f"{row['Maximum_Anomaly_Percentage']:>7.2f}%  "
            f"{row['Overall_Inspection_Status']}"
        )

    # ------------------------------------------------------------
    # GIS availability
    # ------------------------------------------------------------

    print("\n" + "-" * 78)
    print("GIS ATTRIBUTE AVAILABILITY")
    print("-" * 78)

    print("\nAvailable:")
    print("YES - Junction assets")
    print("YES - Pump assets")
    print("YES - Tank assets")
    print("YES - Hydraulic observations")

    print("\nNot available:")
    print("NOT AVAILABLE - Latitude")
    print("NOT AVAILABLE - Longitude")
    print("NOT AVAILABLE - Pipe material")
    print("NOT AVAILABLE - Installation year")
    print("NOT AVAILABLE - Pipe age")
    print("NOT AVAILABLE - Zone")

    print(
        "\nGIS attributes were not fabricated."
    )

    # ------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------

    print("\n" + "=" * 78)
    print("NETWORK METADATA ANALYSIS COMPLETED")
    print("=" * 78)

    print("\nOutput files:")
    print(detailed_output)
    print(summary_output)
    print(gis_output)


# ================================================================
# RUN
# ================================================================

if __name__ == "__main__":
    main()