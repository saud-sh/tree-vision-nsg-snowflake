from pathlib import Path
import re
import pandas as pd
import pydeck as pdk
import streamlit as st

# -----------------------------------------------------------------------------
# Page Config & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Tree Vision | NSG Spatial Data Product",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        div[data-testid="stMetric"] {
            background-color: #0E1525;
            border: 1px solid #1E293B;
            padding: 14px 18px;
            border-radius: 10px;
        }
        div[data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.85rem;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            color: #F8FAFC;
            font-size: 1.6rem;
            font-weight: 700;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
            border: 1px solid #10B981;
            color: #34D399;
            background-color: rgba(16, 185, 129, 0.1);
        }
        .badge-blue {
            border-color: #38BDF8;
            color: #7DD3FC;
            background-color: rgba(56, 189, 248, 0.1);
        }
        .arch-card {
            background-color: #0E1525;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 16px;
            height: 100%;
        }
        .arch-card h4 {
            margin: 0 0 8px 0;
            color: #38BDF8;
        }
        .arch-card p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.9rem;
            line-height: 1.5;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Paths & Reference Data (Hail Region, Saudi Arabia)
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
EVAL_FILE = DATA_DIR / "evaluation_results.txt"
DEMO_CSV = DATA_DIR / "sample_detections_demo.csv"

DEFAULT_METRICS = {
    "mAP50": 0.9209,
    "mAP50_95": 0.6407,
    "Precision": 0.8903,
    "Recall": 0.9155,
    "F1_Score": 0.9027,
}

# Representative Hail Region coordinates (for UI demo mode)
DEFAULT_DEMO_ROWS = [
    {"DETECTION_ID": "HL-2019-001", "IMAGE_ID": "SAT_HL_004", "LATITUDE": 27.5114, "LONGITUDE": 41.7208, "CAPTURE_YEAR": 2019, "REGION_NAME": "Hail_Central", "CLASS_LABEL": "tree", "CONFIDENCE": 0.91, "H3_CELL_RES7": "8752c2b21ffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2020-014", "IMAGE_ID": "SAT_HL_019", "LATITUDE": 27.5350, "LONGITUDE": 41.6820, "CAPTURE_YEAR": 2020, "REGION_NAME": "Hail_North", "CLASS_LABEL": "tree", "CONFIDENCE": 0.89, "H3_CELL_RES7": "8752c2b25ffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2021-032", "IMAGE_ID": "SAT_HL_041", "LATITUDE": 27.4950, "LONGITUDE": 41.6450, "CAPTURE_YEAR": 2021, "REGION_NAME": "Aja_Mountains", "CLASS_LABEL": "tree", "CONFIDENCE": 0.94, "H3_CELL_RES7": "8752c2b03ffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2022-058", "IMAGE_ID": "SAT_HL_078", "LATITUDE": 27.5620, "LONGITUDE": 41.7350, "CAPTURE_YEAR": 2022, "REGION_NAME": "Hail_North", "CLASS_LABEL": "tree", "CONFIDENCE": 0.92, "H3_CELL_RES7": "8752c2b2cffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2023-089", "IMAGE_ID": "SAT_HL_112", "LATITUDE": 27.4810, "LONGITUDE": 41.7510, "CAPTURE_YEAR": 2023, "REGION_NAME": "Hail_East", "CLASS_LABEL": "tree", "CONFIDENCE": 0.95, "H3_CELL_RES7": "8752c2b6affffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2024-104", "IMAGE_ID": "SAT_HL_146", "LATITUDE": 27.5900, "LONGITUDE": 41.6600, "CAPTURE_YEAR": 2024, "REGION_NAME": "Al_Khutta", "CLASS_LABEL": "tree", "CONFIDENCE": 0.93, "H3_CELL_RES7": "8752c2a1bffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2025-127", "IMAGE_ID": "SAT_HL_189", "LATITUDE": 27.5220, "LONGITUDE": 41.6980, "CAPTURE_YEAR": 2025, "REGION_NAME": "Hail_Central", "CLASS_LABEL": "tree", "CONFIDENCE": 0.96, "H3_CELL_RES7": "8752c2b21ffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
    {"DETECTION_ID": "HL-2025-141", "IMAGE_ID": "SAT_HL_204", "LATITUDE": 27.4700, "LONGITUDE": 41.6220, "CAPTURE_YEAR": 2025, "REGION_NAME": "Aja_Mountains", "CLASS_LABEL": "tree", "CONFIDENCE": 0.90, "H3_CELL_RES7": "8752c2b01ffffff", "DATA_ORIGIN": "SAMPLE_FOR_UI_DEMO"},
]


def parse_evaluation_metrics(path: Path) -> dict[str, float]:
    metrics = DEFAULT_METRICS.copy()
    if not path.exists():
        return metrics

    text = path.read_text(encoding="utf-8", errors="ignore")
    patterns = {
        "mAP50": r"mAP\s*@?\s*50\s*[:=]\s*([0-9.]+)",
        "mAP50_95": r"mAP\s*@?\s*50[-–]95\s*[:=]\s*([0-9.]+)",
        "Precision": r"precision\s*[:=]\s*([0-9.]+)",
        "Recall": r"recall\s*[:=]\s*([0-9.]+)",
        "F1_Score": r"f1[-_\s]*score\s*[:=]\s*([0-9.]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                metrics[key] = float(match.group(1))
            except ValueError:
                pass
    return metrics


@st.cache_data
def load_detections() -> pd.DataFrame:
    if DEMO_CSV.exists():
        df = pd.read_csv(DEMO_CSV)
    else:
        df = pd.DataFrame(DEFAULT_DEMO_ROWS)

    for col in ["DETECTION_ID", "IMAGE_ID", "LATITUDE", "LONGITUDE", "CAPTURE_YEAR", "REGION_NAME", "CLASS_LABEL", "CONFIDENCE"]:
        if col not in df.columns:
            df[col] = None
    if "H3_CELL_RES7" not in df.columns:
        df["H3_CELL_RES7"] = "PENDING_SNOWFLAKE_H3"
    if "DATA_ORIGIN" not in df.columns:
        df["DATA_ORIGIN"] = "SAMPLE_FOR_UI_DEMO"

    df["LATITUDE"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    df["LONGITUDE"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    df["CONFIDENCE"] = pd.to_numeric(df["CONFIDENCE"], errors="coerce")
    df["CAPTURE_YEAR"] = pd.to_numeric(df["CAPTURE_YEAR"], errors="coerce").astype("Int64")
    return df.dropna(subset=["LATITUDE", "LONGITUDE"]).copy()


metrics = parse_evaluation_metrics(EVAL_FILE)
df = load_detections()

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛰️ Filter Controls")
    st.caption("Region of Interest: **Hail, Saudi Arabia**")

    years = sorted(df["CAPTURE_YEAR"].dropna().unique().tolist())
    selected_years = st.multiselect("Capture Year", options=years, default=years)

    regions = sorted(df["REGION_NAME"].dropna().astype(str).unique().tolist())
    selected_regions = st.multiselect("Sub-Region", options=regions, default=regions)

    min_conf = st.slider("Min Detection Confidence", 0.0, 1.0, 0.85, 0.01)

    st.divider()
    st.markdown("### Data Mode")
    st.caption(
        "**Demo Mode (Active):** Displaying representative Hail coordinates (`SAMPLE_FOR_UI_DEMO`) "
        "alongside verified YOLOv8 evaluation metrics.\n\n"
        "**Production Mode:** Ready to query `TREE_VISION_NSG.APP.VW_NSG_H3_SHARING` in Snowflake."
    )

filtered = df.copy()
if selected_years:
    filtered = filtered[filtered["CAPTURE_YEAR"].isin(selected_years)]
if selected_regions:
    filtered = filtered[filtered["REGION_NAME"].astype(str).isin(selected_regions)]
filtered = filtered[filtered["CONFIDENCE"].fillna(0) >= min_conf]

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <span class="badge">YOLOv8 · Computer Vision</span>
    <span class="badge badge-blue">Snowflake Medallion · H3 Res 7</span>
    <span class="badge">Region: Hail, Saudi Arabia</span>
    """,
    unsafe_allow_html=True,
)
st.title("Tree Vision — Spatial Intelligence & Monitoring Platform")
st.markdown(
    "End-to-end Earth Observation data product transforming **YOLOv8** satellite tree detections in **Hail, Saudi Arabia** "
    "into a governed **Snowflake Medallion** architecture (`BRONZE → SILVER → GOLD → APP`) indexed with **Uber H3** hexagons "
    "for scalable geospatial analytics and secure data sharing."
)

# Top KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Study Footprint", "4,478 Trees", "216 Sites · 21 Yrs")
k2.metric("YOLOv8 mAP@50", f"{metrics['mAP50']:.4f}", "Verified Eval")
k3.metric("F1-Score", f"{metrics['F1_Score']:.4f}", "Balanced Accuracy")
k4.metric("Precision / Recall", f"{metrics['Precision']:.2f} / {metrics['Recall']:.2f}", "High Recall")
k5.metric("Filtered View", f"{len(filtered)} pts", "Hail Demo Sample")

st.write("")

# -----------------------------------------------------------------------------
# Navigation Tabs
# -----------------------------------------------------------------------------
tab_map, tab_model, tab_arch, tab_data = st.tabs(
    [
        "🗺️ Spatial Intelligence (Hail)",
        "📊 YOLOv8 Evaluation",
        "🏗️ Snowflake & H3 Architecture",
        "🛡️ Data Governance & Lineage",
    ]
)

with tab_map:
    col_map, col_side = st.columns([1.65, 1])

    with col_map:
        st.subheader("Geospatial Detection Distribution — Hail Region")
        if not filtered.empty:
            layer = pdk.Layer(
                "ScatterplotLayer",
                data=filtered,
                get_position=["LONGITUDE", "LATITUDE"],
                get_radius=420,
                get_fill_color=[16, 185, 129, 200],
                get_line_color=[255, 255, 255, 180],
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
            )
            view_state = pdk.ViewState(
                latitude=float(filtered["LATITUDE"].mean()),
                longitude=float(filtered["LONGITUDE"].mean()),
                zoom=11.0,
                pitch=30,
            )
            st.pydeck_chart(
                pdk.Deck(
                    map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
                    layers=[layer],
                    initial_view_state=view_state,
                    tooltip={
                        "html": (
                            "<b>ID:</b> {DETECTION_ID}<br/>"
                            "<b>Sub-Region:</b> {REGION_NAME}<br/>"
                            "<b>Year:</b> {CAPTURE_YEAR}<br/>"
                            "<b>Confidence:</b> {CONFIDENCE}<br/>"
                            "<b>H3 (Res 7):</b> {H3_CELL_RES7}"
                        ),
                        "style": {"backgroundColor": "#0F172A", "color": "#F8FAFC"},
                    },
                )
            )
        else:
            st.warning("No detections match the current filter criteria.")

    with col_side:
        st.subheader("Temporal Trend (Detections by Year)")
        if not filtered.empty:
            yearly = (
                filtered.groupby("CAPTURE_YEAR", dropna=True)["DETECTION_ID"]
                .count()
                .reset_index(name="DETECTIONS")
                .sort_values("CAPTURE_YEAR")
            )
            st.bar_chart(yearly.set_index("CAPTURE_YEAR")["DETECTIONS"], color="#10B981")

            st.subheader("Sub-Region Breakdown")
            region_counts = (
                filtered.groupby("REGION_NAME")["DETECTION_ID"]
                .count()
                .reset_index(name="DETECTIONS")
                .sort_values("DETECTIONS", ascending=False)
            )
            st.dataframe(region_counts, use_container_width=True, hide_index=True)

with tab_model:
    st.subheader("YOLOv8 Model Performance — Verified Metrics")
    st.caption("Source: `data/evaluation_results.txt`")

    eval_df = pd.DataFrame(
        [
            {"Metric": "mAP@50", "Score": metrics["mAP50"], "Operational Meaning": "Overall detection accuracy at 50% IoU threshold."},
            {"Metric": "mAP@50-95", "Score": metrics["mAP50_95"], "Operational Meaning": "Strict localization precision across multiple IoU thresholds."},
            {"Metric": "Precision", "Score": metrics["Precision"], "Operational Meaning": "Low false-positive rate in arid/urban Hail terrain."},
            {"Metric": "Recall", "Score": metrics["Recall"], "Operational Meaning": "Strong tree canopy coverage across varied lighting & density."},
            {"Metric": "F1-Score", "Score": metrics["F1_Score"], "Operational Meaning": "Balanced harmonic mean of Precision and Recall."},
        ]
    )
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
    with c2:
        st.bar_chart(eval_df.set_index("Metric")["Score"], color="#38BDF8")

with tab_arch:
    st.subheader("Snowflake Medallion Architecture & H3 Indexing")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown(
            '<div class="arch-card"><h4>1. BRONZE (Raw)</h4><p>Ingests raw YOLOv8 detections & evaluation runs with file lineage, timestamps, and <code>DATA_ORIGIN</code> tagging.</p></div>',
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            '<div class="arch-card"><h4>2. SILVER (Spatial)</h4><p>Deduplicates records, validates coordinates, converts Lat/Lon to <code>GEOGRAPHY</code> points, and computes <b>H3 Res 7</b> cells.</p></div>',
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            '<div class="arch-card"><h4>3. GOLD (Analytics)</h4><p>Aggregates detections per H3 cell, year, and sub-region into star-ready tables (<code>FACT_H3_SUMMARY</code> & <code>FACT_MODEL_RUN</code>).</p></div>',
            unsafe_allow_html=True,
        )
    with a4:
        st.markdown(
            '<div class="arch-card"><h4>4. APP (Secure Share)</h4><p>Exposes <code>APP.VW_NSG_H3_SHARING</code> as a Snowflake Secure View ready for downstream BI and Streamlit Cloud.</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("**Production Query (`TREE_VISION_NSG.APP.VW_NSG_H3_SHARING`)**")
    st.code(
        """
SELECT
  CAPTURE_YEAR,
  REGION_NAME,
  CLASS_LABEL,
  H3_CELL_RES7,
  DETECTION_COUNT,
  AVG_CONFIDENCE,
  DATA_ORIGIN
FROM TREE_VISION_NSG.APP.VW_NSG_H3_SHARING
WHERE DATA_ORIGIN = 'VERIFIED_EXPORT'
ORDER BY CAPTURE_YEAR DESC, DETECTION_COUNT DESC;
        """.strip(),
        language="sql",
    )

with tab_data:
    st.subheader("Active Dataset Preview & Lineage")
    st.info(
        "**Transparency Note:** The rows below are labeled `SAMPLE_FOR_UI_DEMO` representing Hail, Saudi Arabia "
        "for live portfolio demonstration. Full ingestion of all 4,478 detections across 216 sites is handled by "
        "`sql/01_snowflake_medallion_h3.sql`."
    )
    st.dataframe(filtered, use_container_width=True, hide_index=True)

st.divider()
st.caption("Built for **New Space Group (NSG)** Geospatial & Data Engineering review · Repository: `saud-sh/tree-vision-nsg-snowflake`")