import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Water Monitoring",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
#MainMenu {visibility:hidden;}
header {visibility:hidden;}
footer {visibility:hidden;}

.stApp {
    background: #f4f6f8;
}

.block-container {
    max-width: 1500px;
    padding: 12px 22px 6px 22px;
}

.kpi {
    height: 70px;
    background: #ffffff;
    border: 1px solid #e1e5e8;
    border-radius: 7px;
    padding: 8px 11px;
}

.kpi-label {
    font-size: 8px;
    font-weight: 700;
    color: #7b858e;
    text-transform: uppercase;
    letter-spacing: .45px;
}

.kpi-value {
    font-size: 20px;
    font-weight: 800;
    color: #17212b;
    margin-top: 2px;
}

.kpi-note {
    font-size: 8px;
    color: #6d7780;
}

.section-title {
    font-size: 11px;
    font-weight: 800;
    color: #27333d;
    letter-spacing: .5px;
    margin-top: 7px;
    margin-bottom: 3px;
}

.small-card {
    background: #ffffff;
    border: 1px solid #e1e5e8;
    border-radius: 7px;
    padding: 6px 8px;
    height: 47px;
}

.small-label {
    font-size: 7px;
    color: #7b858e;
    text-transform: uppercase;
}

.small-value {
    font-size: 14px;
    font-weight: 750;
    color: #25313b;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\HP\OneDrive\Pictures\PRJ122_Water_Monitoring"

QUALITY_FILE = os.path.join(
    BASE_DIR,
    "data",
    "water_quality",
    "water_quality_potability.csv"
)

WDN_DIR = os.path.join(
    BASE_DIR,
    "data",
    "wdn",
    "10k_dhpfs_EPYNET_b_ctown_18042023"
)

TRN_DIR = os.path.join(WDN_DIR, "trn")

FAULT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "fault_disturbance"
)

FAULT_RESULTS_FILE = os.path.join(
    BASE_DIR,
    "outputs",
    "fault_analysis_results.csv"
)

HISTORICAL_INSPECTION_FILE = os.path.join(
    BASE_DIR,
    "outputs",
    "historical_inspection_results.csv"
)


# ============================================================
# LOAD WATER QUALITY DATA
# ============================================================

@st.cache_data
def load_quality():
    df = pd.read_csv(QUALITY_FILE)
    df.columns = df.columns.astype(str).str.strip()
    return df


try:
    quality = load_quality()
except Exception as exc:
    st.error(f"Could not load water-quality data: {exc}")
    st.stop()


# ============================================================
# COLUMN FINDER
# ============================================================

def find_col(df, names):
    normalized = {}

    for col in df.columns:
        key = (
            str(col)
            .lower()
            .replace("_", "")
            .replace(" ", "")
            .replace("-", "")
        )
        normalized[key] = col

    for name in names:
        key = (
            name.lower()
            .replace("_", "")
            .replace(" ", "")
            .replace("-", "")
        )

        if key in normalized:
            return normalized[key]

    return None


PH = find_col(quality, ["ph"])
HARDNESS = find_col(quality, ["Hardness"])
SOLIDS = find_col(quality, ["Solids"])
CHLORAMINES = find_col(quality, ["Chloramines"])
SULFATE = find_col(quality, ["Sulfate"])
CONDUCTIVITY = find_col(quality, ["Conductivity"])

ORGANIC = find_col(
    quality,
    ["Organic_Carbon", "Organic Carbon", "OrganicCarbon"]
)

TRIHALO = find_col(
    quality,
    ["Trihalomethanes", "Trihalomethane"]
)

TURBIDITY = find_col(quality, ["Turbidity"])
TARGET = find_col(quality, ["Potability"])


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
    PH,
    HARDNESS,
    SOLIDS,
    CHLORAMINES,
    SULFATE,
    CONDUCTIVITY,
    ORGANIC,
    TRIHALO,
    TURBIDITY,
    TARGET
]

if any(col is None for col in required):
    st.error("Required water-quality columns were not found.")
    st.write("Available columns:", list(quality.columns))
    st.stop()


# ============================================================
# TRAIN WATER QUALITY MODEL
# ============================================================

@st.cache_resource
def train_water_model(df):
    features = [
        PH,
        HARDNESS,
        SOLIDS,
        CHLORAMINES,
        SULFATE,
        CONDUCTIVITY,
        ORGANIC,
        TRIHALO,
        TURBIDITY
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    ) * 100

    return model, accuracy


model, accuracy = train_water_model(quality)


# ============================================================
# WATER QUALITY RISK ANALYSIS
# ============================================================

features = [
    PH,
    HARDNESS,
    SOLIDS,
    CHLORAMINES,
    SULFATE,
    CONDUCTIVITY,
    ORGANIC,
    TRIHALO,
    TURBIDITY
]

all_probabilities = model.predict_proba(quality[features])

# This assumes the dataset's Potability class 0 means not potable.
class_zero_index = list(model.classes_).index(0)

not_potable_probability = all_probabilities[:, class_zero_index]

high_risk_mask = not_potable_probability >= 0.66

medium_risk_mask = (
    (not_potable_probability >= 0.33)
    & (not_potable_probability < 0.66)
)

safe_mask = not_potable_probability < 0.33

total_samples = len(quality)

high_risk_percent = high_risk_mask.mean() * 100
medium_risk_percent = medium_risk_mask.mean() * 100
safe_percent = safe_mask.mean() * 100


# ============================================================
# REFERENCE WATER SAMPLE
# ============================================================

water_values = {
    "pH": float(quality[PH].median()),
    "Turbidity": float(quality[TURBIDITY].median()),
    "Solids": float(quality[SOLIDS].median()),
    "Conductivity": float(quality[CONDUCTIVITY].median()),
    "Chloramines": float(quality[CHLORAMINES].median()),
    "Sulfate": float(quality[SULFATE].median()),
    "Organic Carbon": float(quality[ORGANIC].median()),
    "Trihalomethanes": float(quality[TRIHALO].median())
}

reference = pd.DataFrame(
    [[
        water_values["pH"],
        float(quality[HARDNESS].median()),
        water_values["Solids"],
        water_values["Chloramines"],
        water_values["Sulfate"],
        water_values["Conductivity"],
        water_values["Organic Carbon"],
        water_values["Trihalomethanes"],
        water_values["Turbidity"]
    ]],
    columns=features
)

reference_probability = model.predict_proba(reference)[0]

class_indices = list(model.classes_)
not_potable_index = class_indices.index(0)

reference_risk_probability = (
    reference_probability[not_potable_index] * 100
)

if reference_risk_probability >= 66:
    water_status = "HIGH RISK"
elif reference_risk_probability >= 33:
    water_status = "MEDIUM RISK"
else:
    water_status = "SAFE"


# ============================================================
# LOAD C-TOWN WDN DATA
# ============================================================

@st.cache_data
def load_wdn():
    import zarr

    root = zarr.open(
        TRN_DIR,
        mode="r"
    )

    heads = np.asarray(root["junc_heads"])
    demands = np.asarray(root["junc_demands"])
    pump_flows = np.asarray(root["pump_flows"])
    pump_speeds = np.asarray(root["pump_speeds"])
    tank_flows = np.asarray(root["tank_flows"])
    tank_levels = np.asarray(root["tank_level"])

    return (
        heads,
        demands,
        pump_flows,
        pump_speeds,
        tank_flows,
        tank_levels
    )


try:
    wdn = load_wdn()
except Exception as exc:
    st.error(f"C-Town WDN data could not be loaded: {exc}")
    st.stop()


(
    heads,
    demands,
    pump_flows,
    pump_speeds,
    tank_flows,
    tank_levels
) = wdn


# ============================================================
# LOAD FAULT RESULTS
# ============================================================

@st.cache_data
def load_fault_results():
    try:
        df = pd.read_csv(FAULT_RESULTS_FILE)
        df.columns = df.columns.astype(str).str.strip()
        return df
    except Exception:
        return pd.DataFrame()


fault_results = load_fault_results()


# ============================================================
# LOAD HISTORICAL INSPECTION
# ============================================================

@st.cache_data
def load_historical_inspection():
    if not os.path.isfile(HISTORICAL_INSPECTION_FILE):
        return pd.DataFrame(), (
            f"Historical CSV file not found: "
            f"{HISTORICAL_INSPECTION_FILE}"
        )

    try:
        df = pd.read_csv(
            HISTORICAL_INSPECTION_FILE,
            encoding="utf-8-sig"
        )

        df.columns = df.columns.astype(str).str.strip()

        if df.empty:
            return df, "The historical inspection CSV is empty."

        def normalize_column(name):
            return (
                str(name)
                .strip()
                .lower()
                .replace("_", "")
                .replace("-", "")
                .replace(" ", "")
            )

        source_aliases = {
            "source",
            "dataset",
            "datasource",
            "datasetname",
            "sourcename",
            "category",
            "recordtype",
            "analysis",
            "analysistype"
        }

        source_column = next(
            (
                col for col in df.columns
                if normalize_column(col) in source_aliases
            ),
            None
        )

        if source_column is not None and source_column != "source":
            df = df.rename(
                columns={source_column: "source"}
            )

        # If the source column is missing, attempt to classify records
        # using existing text fields. No missing measurements are invented.
        if "source" not in df.columns:
            text_columns = df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()

            if not text_columns:
                return df, (
                    "The CSV contains no source column or text fields "
                    "to identify the dataset."
                )

            combined_text = (
                df[text_columns]
                .fillna("")
                .astype(str)
                .agg(" ".join, axis=1)
                .str.lower()
            )

            df["source"] = np.select(
                [
                    combined_text.str.contains(
                        r"fault|disturbance|leakage|blockage",
                        regex=True,
                        na=False
                    ),
                    combined_text.str.contains(
                        r"water.?quality|potability",
                        regex=True,
                        na=False
                    ),
                    combined_text.str.contains(
                        r"wdn|hydraulic|junction|pump|tank|network",
                        regex=True,
                        na=False
                    )
                ],
                [
                    "Fault & Disturbance",
                    "Water Quality",
                    "WDN Hydraulic"
                ],
                default="Unclassified"
            )

        df["source"] = (
            df["source"]
            .astype(str)
            .str.strip()
        )

        return df, None

    except Exception as exc:
        return pd.DataFrame(), (
            f"Could not read historical inspection CSV: {exc}"
        )


historical_df, historical_error = load_historical_inspection()


# ============================================================
# LEAKAGE INDICATORS
# ============================================================

leakage_flow = 0.000149
leakage_pressure = 1233.045936
leakage_valve_opening = 24.331923


# ============================================================
# BLOCKAGE INDICATORS
# ============================================================

blockage_pump1_pressure = 35244.538008
blockage_pump2_pressure = 23256.091136
blockage_consumer1_flow = 0.000094
blockage_consumer2_flow = 0.000058

leakage_status = "DETECTED"
blockage_status = "DETECTED"


# ============================================================
# HYDRAULIC ANALYSIS
# ============================================================

avg_head = float(np.mean(heads))
avg_demand = float(np.mean(demands))
avg_pump_flow = float(np.mean(pump_flows))
avg_pump_speed = float(np.mean(pump_speeds))
avg_tank_level = float(np.mean(tank_levels))


# ============================================================
# THREE-LEVEL HYDRAULIC STATUS
# ============================================================

head_mean = np.mean(heads)
head_std = np.std(heads)

lower_limit = head_mean - 2 * head_std
upper_limit = head_mean + 2 * head_std

warning_lower = head_mean - head_std
warning_upper = head_mean + head_std

anomaly_mask = (
    (heads < lower_limit)
    | (heads > upper_limit)
)

warning_mask = (
    (
        (heads < warning_lower)
        & (heads >= lower_limit)
    )
    |
    (
        (heads > warning_upper)
        & (heads <= upper_limit)
    )
)

anomaly_percent = anomaly_mask.mean() * 100


# ============================================================
# LATEST SNAPSHOT
# ============================================================

latest_heads = heads[-1]

latest_status = []

for value in latest_heads:
    if value < lower_limit or value > upper_limit:
        latest_status.append("ABNORMAL")
    elif value < warning_lower or value > warning_upper:
        latest_status.append("WARNING")
    else:
        latest_status.append("NORMAL")

latest_normal_count = latest_status.count("NORMAL")
latest_warning_count = latest_status.count("WARNING")
latest_abnormal_count = latest_status.count("ABNORMAL")

network_status = "WARNING" if anomaly_percent >= 5 else "NORMAL"


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div style="font-size:25px;font-weight:800;'
    'color:#17212b;">'
    'COMPREHENSIVE WATER SUPPLY DISTRIBUTION MONITORING'
    '</div>',
    unsafe_allow_html=True
)



# ============================================================
# KPI CARDS
# ============================================================

c1, c2, c3, c4, c5, c6, c7 = st.columns(
    7,
    gap="small"
)

kpis = [
    ("Leakage Detection", leakage_status, "Inspection analysis"),
    ("Blockage Detection", blockage_status, "Inspection analysis"),
    ("Average Head", f"{avg_head:.2f}", "C-Town WDN"),
    ("Average Demand", f"{avg_demand:.3f}", "Junction demand"),
    ("pH", f"{water_values['pH']:.2f}", "Dataset median"),
    ("Turbidity", f"{water_values['Turbidity']:.2f}", "Dataset median"),
    ("Accuracy", f"{accuracy:.2f}%", f"Network: {network_status}")
]

for col, (label, value, note) in zip(
    [c1, c2, c3, c4, c5, c6, c7],
    kpis
):
    with col:
        st.markdown(
            f"""
            <div class="kpi">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# MAIN AREA
# ============================================================

map_col, quality_col = st.columns(
    [2.05, 1],
    gap="medium"
)


# ============================================================
# DISTRIBUTION NETWORK MAP
# ============================================================

with map_col:
    st.markdown(
        '<div class="section-title">DISTRIBUTION NETWORK</div>',
        unsafe_allow_html=True
    )

    total_nodes = len(latest_heads)

    selected = np.linspace(
        0,
        total_nodes - 1,
        min(60, total_nodes)
    ).astype(int)

    selected_heads = latest_heads[selected]

    cols = 10
    rows = int(np.ceil(len(selected) / cols))

    x = []
    y = []

    for i in range(len(selected)):
        row = i // cols
        col = i % cols

        x.append(
            col * 10 + np.sin(i * 1.4) * 1.4
        )

        y.append(
            (rows - 1 - row) * 9 + np.cos(i * 1.2) * 1.2
        )

    x = np.array(x)
    y = np.array(y)

    selected_status = []

    for value in selected_heads:
        if value < lower_limit or value > upper_limit:
            selected_status.append("ABNORMAL")
        elif value < warning_lower or value > warning_upper:
            selected_status.append("WARNING")
        else:
            selected_status.append("NORMAL")

    edge_x = []
    edge_y = []

    for row in range(rows):
        for col in range(cols):
            i = row * cols + col

            if i >= len(selected):
                continue

            if col < cols - 1 and i + 1 < len(selected):
                j = i + 1
                edge_x.extend([x[i], x[j], None])
                edge_y.extend([y[i], y[j], None])

            if row < rows - 1 and i + cols < len(selected):
                j = i + cols
                edge_x.extend([x[i], x[j], None])
                edge_y.extend([y[i], y[j], None])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#b7c2ca", width=2),
            hoverinfo="skip",
            showlegend=False
        )
    )

    status_styles = {
        "NORMAL": "#21a366",
        "WARNING": "#e7b416",
        "ABNORMAL": "#d94141"
    }

    for status, color in status_styles.items():
        indices = [
            i for i, current in enumerate(selected_status)
            if current == status
        ]

        fig.add_trace(
            go.Scatter(
                x=x[indices],
                y=y[indices],
                mode="markers",
                marker=dict(
                    size=9 if status != "ABNORMAL" else 11,
                    color=color,
                    line=dict(color="white", width=1)
                ),
                text=[
                    f"Junction {selected[i] + 1}"
                    for i in indices
                ],
                customdata=[
                    selected_heads[i]
                    for i in indices
                ],
                hovertemplate=(
                    "<b>%{text}</b>"
                    "<br>Head: %{customdata:.2f}"
                    f"<br>Status: {status}"
                    "<extra></extra>"
                ),
                showlegend=False
            )
        )

    fig.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fbfcfd",
        xaxis=dict(visible=False),
        yaxis=dict(
            visible=False,
            scaleanchor="x",
            scaleratio=1
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown(
        "🟢 **NORMAL** &nbsp;&nbsp; "
        "🟡 **WARNING** &nbsp;&nbsp; "
        "🔴 **ABNORMAL**",
        unsafe_allow_html=True
    )


# ============================================================
# WATER QUALITY RISK
# ============================================================

with quality_col:
    st.markdown(
        '<div class="section-title">WATER QUALITY RISK</div>',
        unsafe_allow_html=True
    )

    donut = go.Figure(
        go.Pie(
            values=[
                safe_percent,
                medium_risk_percent,
                high_risk_percent
            ],
            labels=[
                "SAFE",
                "MEDIUM RISK",
                "HIGH RISK"
            ],
            hole=0.64,
            textinfo="none",
            marker=dict(
                colors=[
                    "#21a366",
                    "#e7b416",
                    "#d94141"
                ],
                line=dict(color="white", width=2)
            ),
            hovertemplate=(
                "<b>%{label}</b>"
                "<br>%{value:.2f}%"
                "<extra></extra>"
            )
        )
    )

    donut.update_layout(
        height=170,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            y=-0.02,
            x=0.5,
            xanchor="center",
            font=dict(size=8)
        ),
        annotations=[
            dict(
                text=f"<b>{high_risk_percent:.1f}%</b>",
                x=0.5,
                y=0.53,
                showarrow=False,
                font=dict(size=18, color="#d94141")
            ),
            dict(
                text="HIGH RISK",
                x=0.5,
                y=0.39,
                showarrow=False,
                font=dict(size=8, color="#74808a")
            )
        ]
    )

    st.plotly_chart(
        donut,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(
            f"""
            <div style="text-align:center;font-size:9px;color:#21a366;">
                <b>SAFE</b><br>{safe_percent:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    with r2:
        st.markdown(
            f"""
            <div style="text-align:center;font-size:9px;color:#b88700;">
                <b>MEDIUM</b><br>{medium_risk_percent:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    with r3:
        st.markdown(
            f"""
            <div style="text-align:center;font-size:9px;color:#d94141;">
                <b>HIGH</b><br>{high_risk_percent:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    quality_table = pd.DataFrame({
        "Parameter": [
            "pH",
            "Turbidity",
            "Solids",
            "Conductivity",
            "Chloramines",
            "Sulfate",
            "Organic Carbon",
            "Trihalomethanes"
        ],
        "Value": [
            f"{water_values['pH']:.2f}",
            f"{water_values['Turbidity']:.2f}",
            f"{water_values['Solids']:.1f}",
            f"{water_values['Conductivity']:.1f}",
            f"{water_values['Chloramines']:.2f}",
            f"{water_values['Sulfate']:.1f}",
            f"{water_values['Organic Carbon']:.2f}",
            f"{water_values['Trihalomethanes']:.2f}"
        ]
    })

    st.dataframe(
        quality_table,
        hide_index=True,
        use_container_width=True,
        height=165
    )


# ============================================================
# BOTTOM AREA
# ============================================================

analysis_col, inspection_col, alert_col = st.columns(
    [1.1, 1.15, 1.15],
    gap="medium"
)


# ============================================================
# NETWORK ANALYSIS
# ============================================================

with analysis_col:
    st.markdown(
        '<div class="section-title">NETWORK ANALYSIS</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.markdown(
            f"""
            <div class="small-card">
                <div class="small-label">Average Head</div>
                <div class="small-value">{avg_head:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            f"""
            <div class="small-card">
                <div class="small-label">Demand</div>
                <div class="small-value">{avg_demand:.3f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    a, b = st.columns(2)

    with a:
        st.markdown(
            f"""
            <div class="small-card">
                <div class="small-label">Pump Flow</div>
                <div class="small-value">{avg_pump_flow:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            f"""
            <div class="small-card">
                <div class="small-label">Anomaly</div>
                <div class="small-value">{anomaly_percent:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    network_table = pd.DataFrame({
        "Metric": [
            "Normal Junctions",
            "Warning Junctions",
            "Abnormal Junctions",
            "Avg Pump Speed",
            "Avg Tank Level"
        ],
        "Value": [
            latest_normal_count,
            latest_warning_count,
            latest_abnormal_count,
            f"{avg_pump_speed:.2f}",
            f"{avg_tank_level:.2f}"
        ]
    })

    st.dataframe(
        network_table,
        hide_index=True,
        use_container_width=True,
        height=145
    )





# ============================================================
# LEAKAGE & BLOCKAGE ANALYSIS
# ============================================================

with inspection_col:
    st.markdown(
        '<div class="section-title">'
        'LEAKAGE & BLOCKAGE ANALYSIS'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="
            font-size:9px;
            font-weight:800;
            color:#d94141;
            margin-bottom:3px;">
            LEAKAGE INDICATORS
        </div>
        """,
        unsafe_allow_html=True
    )

    leakage_table = pd.DataFrame({
        "Parameter": [
            "Leakage Flow",
            "Control Valve Pressure",
            "Valve Opening"
        ],
        "Recorded Value": [
            f"{leakage_flow:.6f}",
            f"{leakage_pressure:.2f}",
            f"{leakage_valve_opening:.2f}"
        ]
    })

    st.dataframe(
        leakage_table,
        hide_index=True,
        use_container_width=True,
        height=125
    )

    st.markdown(
        """
        <div style="
            font-size:9px;
            font-weight:800;
            color:#b88700;
            margin-top:5px;
            margin-bottom:3px;">
            BLOCKAGE INDICATORS
        </div>
        """,
        unsafe_allow_html=True
    )

    blockage_table = pd.DataFrame({
        "Parameter": [
            "Pump 1 Pressure",
            "Pump 2 Pressure",
            "Consumer 1 Flow",
            "Consumer 2 Flow"
        ],
        "Recorded Value": [
            f"{blockage_pump1_pressure:.2f}",
            f"{blockage_pump2_pressure:.2f}",
            f"{blockage_consumer1_flow:.6f}",
            f"{blockage_consumer2_flow:.6f}"
        ]
    })

    st.dataframe(
        blockage_table,
        hide_index=True,
        use_container_width=True,
        height=145
    )


# ============================================================
# ALERTS & NOTIFICATIONS
# ============================================================

with alert_col:
    st.markdown(
        '<div class="section-title">ALERTS & NOTIFICATIONS</div>',
        unsafe_allow_html=True
    )

    if latest_abnormal_count > 0:
        st.error(
            f"ABNORMAL: {latest_abnormal_count} junctions "
            "require inspection."
        )

    if latest_warning_count > 0:
        st.warning(
            f"WARNING: {latest_warning_count} junctions "
            "show moderate deviation."
        )

    if (
        latest_abnormal_count == 0
        and latest_warning_count == 0
    ):
        st.success(
            "NORMAL: All monitored junctions "
            "are within the normal range."
        )

    st.info(
        f"Hydraulic anomaly rate: {anomaly_percent:.2f}%."
    )

    if water_status == "HIGH RISK":
        st.error("Water quality: HIGH RISK.")
    elif water_status == "MEDIUM RISK":
        st.warning("Water quality: MEDIUM RISK.")
    else:
        st.success("Water quality: SAFE.")

    st.error(
        "Leakage indicator detected "
        "during inspection analysis."
    )

    st.warning(
        "Blockage indicator detected "
        "during inspection analysis."
    )


from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# DATASET-BASED SCHEMATIC PIPE NETWORK MAP
# ============================================================

from pathlib import Path

st.divider()
st.subheader("🗺️ Pipe Inspection Network Map")

PROJECT_PATH = Path(BASE_DIR)

PIPE_DATA_PATH = (
    PROJECT_PATH
    / "data"
    / "Pipe Dataset"
    / "condition_assessment_data_anonymized.csv"
)

try:
    if not PIPE_DATA_PATH.exists():
        st.error(f"Pipe dataset not found: {PIPE_DATA_PATH}")

    else:
        pipe_df = pd.read_csv(PIPE_DATA_PATH)
        pipe_df.columns = pipe_df.columns.astype(str).str.strip()

        required_cols = [
            "pipe_ID",
            "region",
            "condition_rating",
            "age",
            "material_type",
        ]

        missing_cols = [
            col for col in required_cols
            if col not in pipe_df.columns
        ]

        if missing_cols:
            st.error(
                "Missing columns in dataset: "
                + ", ".join(missing_cols)
            )

        elif pipe_df.empty:
            st.warning("The pipe inspection dataset is empty.")

        else:
            pipe_df = pipe_df.copy()

            # Clean the data
            for col in required_cols:
                pipe_df[col] = (
                    pipe_df[col]
                    .fillna("Unknown")
                    .astype(str)
                    .str.strip()
                )
                # ==============================
                # CLASSIFY PIPE CONDITION
                # ==============================

            


            pipe_df["Map Status"] = "Unclassified"

            rating = (
                pipe_df["condition_rating"]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )
            pipe_df.loc[
                 rating.eq("green"),
                    "Map Status"
                ] = "Good"
            pipe_df.loc[
                rating.eq("amber"),
                    "Map Status"
                ] = "Moderate"
            pipe_df.loc[
                 rating.eq("red"),
                      "Map Status"
                ] = "Poor"
            # Display summary
            st.subheader("Pipe Condition Summary")
            counts = pipe_df["Map Status"].value_counts()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Good", int(counts.get("Good", 0)))
            c2.metric("Moderate", int(counts.get("Moderate", 0)))
            c3.metric("Poor", int(counts.get("Poor", 0)))
            c4.metric("Unclassified", int(counts.get("Unclassified", 0)))




            # ------------------------------------------------
            # REGION FILTER
            # ------------------------------------------------

            available_regions = sorted(
                pipe_df["region"].unique().tolist()
            )

            selected_regions = st.multiselect(
                "Select region(s) to display",
                options=available_regions,
                default=available_regions,
                key="network_map_regions",
            )

            map_df = pipe_df[
                pipe_df["region"].isin(selected_regions)
            ].copy()

            if map_df.empty:
                st.warning("Select at least one region.")

            else:
                # --------------------------------------------
                # DISPLAY LIMIT
                # --------------------------------------------

                max_limit = min(500, len(map_df))
                default_limit = min(120, max_limit)

                max_display = st.slider(
                    "Maximum pipes to draw",
                    min_value=1,
                    max_value=max_limit,
                    value=default_limit,
                    step=1 if max_limit < 20 else 20,
                    key="network_map_limit",
                )

                if len(map_df) > max_display:
                    map_df = map_df.head(max_display).copy()

                    st.info(
                        f"Displaying {len(map_df)} pipe records. "
                        "Increase the limit to display more."
                    )

                # --------------------------------------------
                # CREATE SCHEMATIC POSITIONS
                # These are not real geographic coordinates.
                # --------------------------------------------

                columns = 10
                map_df = map_df.reset_index(drop=True)

                map_df["map_x"] = 0.0
                map_df["map_y"] = 0.0

                region_names = sorted(
                    map_df["region"].unique().tolist()
                )

                region_row_counts = {
                    region: (
                        int((map_df["region"] == region).sum())
                        + columns - 1
                    ) // columns
                    for region in region_names
                }

                region_offsets = {}
                next_y = 0

                for region in region_names:
                    region_offsets[region] = next_y
                    next_y += region_row_counts[region] + 2

                for region in region_names:
                    indices = map_df.index[
                        map_df["region"] == region
                    ].tolist()

                    for local_i, idx in enumerate(indices):
                        grid_row = local_i // columns
                        grid_col = local_i % columns

                        map_df.loc[idx, "map_x"] = grid_col
                        map_df.loc[idx, "map_y"] = -(
                            region_offsets[region] + grid_row
                        )

                # --------------------------------------------
                # DRAW ILLUSTRATIVE LINKS
                # These are not verified pipe connections.
                # --------------------------------------------

                edge_x = []
                edge_y = []

                for region in region_names:
                    indices = map_df.index[
                        map_df["region"] == region
                    ].tolist()

                    position_to_index = {}

                    for idx in indices:
                        position = (
                            int(map_df.loc[idx, "map_x"]),
                            int(map_df.loc[idx, "map_y"]),
                        )
                        position_to_index[position] = idx

                    for idx in indices:
                        x1 = int(map_df.loc[idx, "map_x"])
                        y1 = int(map_df.loc[idx, "map_y"])

                        for neighbour in [
                            (x1 + 1, y1),
                            (x1, y1 - 1),
                        ]:
                            if neighbour in position_to_index:
                                edge_x.extend(
                                    [x1, neighbour[0], None]
                                )
                                edge_y.extend(
                                    [y1, neighbour[1], None]
                                )

                # --------------------------------------------
                # BUILD NETWORK CHART
                # --------------------------------------------

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=edge_x,
                        y=edge_y,
                        mode="lines",
                        line=dict(
                            color="#93a4b5",
                            width=2
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

                status_colors = {
                    "Good": "#16a34a",
                    "Moderate": "#eab308",
                    "Poor": "#dc2626",
                    "Unclassified": "#64748b",
                }

                for status, color in status_colors.items():
                    part = map_df[
                        map_df["Map Status"] == status
                    ]

                    if part.empty:
                        continue

                    hover_text = [
                        (
                            f"Pipe ID: {row['pipe_ID']}<br>"
                            f"Region: {row['region']}<br>"
                            f"Condition rating: "
                            f"{row['condition_rating']}<br>"
                            f"Age: {row['age']}<br>"
                            f"Material: {row['material_type']}"
                        )
                        for _, row in part.iterrows()
                    ]

                    fig.add_trace(
                        go.Scatter(
                            x=part["map_x"],
                            y=part["map_y"],
                            mode="markers+text",
                            text=part["pipe_ID"],
                            textposition="top center",
                            textfont=dict(
                                size=8,
                                color="#25313b"
                            ),
                            marker=dict(
                                color=color,
                                size=13,
                                symbol="circle",
                                line=dict(
                                    color="white",
                                    width=1
                                )
                            ),
                            hovertext=hover_text,
                            hovertemplate=(
                                "%{hovertext}<extra></extra>"
                            ),
                            name=status,
                        )
                    )

                # Region labels
                for region in region_names:
                    part = map_df[
                        map_df["region"] == region
                    ]

                    fig.add_annotation(
                        x=-1.0,
                        y=float(part["map_y"].max()),
                        text=f"<b>{region}</b>",
                        showarrow=False,
                        xanchor="right",
                        font=dict(
                            size=11,
                            color="#17212b"
                        ),
                    )

                fig.update_layout(
                    height=max(500, 150 * len(region_names)),
                    title="Schematic Pipe Network by Region",
                    plot_bgcolor="#f8fafc",
                    paper_bgcolor="white",
                    margin=dict(
                        l=130,
                        r=20,
                        t=55,
                        b=30
                    ),
                    xaxis=dict(
                        visible=False,
                        range=[-2, columns]
                    ),
                    yaxis=dict(
                        visible=False,
                        autorange="reversed"
                    ),
                    legend_title="Condition",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"displayModeBar": True},
                )

            
                # --------------------------------------------
                # DISPLAY PIPE RECORDS
                # --------------------------------------------

                st.subheader("Displayed Pipe Records")

                detail_cols = [
                    col for col in [
                        "region",
                        "pipe_ID",
                        "condition_rating",
                        "Map Status",
                        "age",
                        "material_type",
                        "diameter",
                        "length",
                        "installation_date",
                        "inspection_date",
                    ]
                    if col in map_df.columns
                ]

                st.dataframe(
                    map_df[detail_cols],
                    use_container_width=True,
                    hide_index=True,
                )

except Exception as error:
    st.error(
        f"Unable to load the pipe inspection map: {error}"
    )
