import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================
# Config + Paths
# =========================
st.set_page_config(page_title="Traffic DSS", layout="wide")

BASE = Path(__file__).parent

DATA_PATH = BASE / "traffic_accidents.csv"
PREV_MODEL_PATH = BASE / "prevention_model.joblib"
TRIAGE_MODEL_PATH = BASE / "triage_model.joblib"
META_PATH = BASE / "model_meta.json"


# =========================
# Feature sets (MUST match training)
# =========================
PREVENTION_FEATURES = [
    "traffic_control_device", "weather_condition", "lighting_condition", "roadway_surface_cond",
    "first_crash_type", "trafficway_type", "alignment", "road_defect", "crash_type",
    "intersection_related_i", "prim_contributory_cause",
    "num_units", "crash_hour", "crash_day_of_week", "crash_month",
]

TRIAGE_FEATURES_REAL = [
    "traffic_control_device", "weather_condition", "lighting_condition", "roadway_surface_cond",
    "first_crash_type", "trafficway_type", "alignment", "road_defect", "crash_type",
    "intersection_related_i", "prim_contributory_cause",
    "num_units", "crash_hour", "crash_day_of_week", "crash_month",
    "damage",
]

REQUIRED_COLS = sorted(set(PREVENTION_FEATURES + TRIAGE_FEATURES_REAL))


# =========================
# Helper functions
# =========================
def file_status():
    return {
        "traffic_accidents.csv": DATA_PATH.exists(),
        "prevention_model.joblib": PREV_MODEL_PATH.exists(),
        "triage_model.joblib": TRIAGE_MODEL_PATH.exists(),
        "model_meta.json": META_PATH.exists(),
        "working_directory": str(BASE),
    }


@st.cache_resource
def load_models():
    prev = joblib.load(PREV_MODEL_PATH)
    tri = joblib.load(TRIAGE_MODEL_PATH)
    return prev, tri


@st.cache_data
def load_data():
    # Load only required columns to reduce memory and speed up startup
    df = pd.read_csv(DATA_PATH, usecols=REQUIRED_COLS)
    return df


@st.cache_data
def build_dropdown_options(df: pd.DataFrame):
    # Compute unique options once for categorical columns
    opts = {}
    for col in df.columns:
        if df[col].dtype == "object":
            vals = df[col].dropna().astype(str).unique().tolist()
            vals.sort()
            # Guard: if empty, Streamlit selectbox breaks UX
            opts[col] = vals if vals else ["UNKNOWN"]
    return opts


def safe_selectbox(label, options, key=None):
    if not options:
        options = ["UNKNOWN"]
    return st.selectbox(label, options, key=key)


# =========================
# UI: Always render something first
# =========================
st.title("Decision Support System for Traffic Accident Severity")
st.caption("Two-brain system: Prevention forecasting + Triage prioritization")

with st.expander("✅ System status (click to expand)", expanded=True):
    status = file_status()
    st.write("Project folder:", status["working_directory"])

    cols = st.columns(4)
    cols[0].metric("CSV", "OK" if status["traffic_accidents.csv"] else "MISSING")
    cols[1].metric("Prevention model", "OK" if status["prevention_model.joblib"] else "MISSING")
    cols[2].metric("Triage model", "OK" if status["triage_model.joblib"] else "MISSING")
    cols[3].metric("Meta", "OK" if status["model_meta.json"] else "MISSING")

    missing = [k for k, v in status.items() if k.endswith((".csv", ".joblib", ".json")) and not v]
    if missing:
        st.error("Missing files. Put these files in the same folder as app.py:\n\n" + "\n".join(missing))
        st.stop()

# Load meta safely (fast)
try:
    meta = json.loads(META_PATH.read_text())
except Exception as e:
    st.error("Failed to read model_meta.json")
    st.exception(e)
    st.stop()

PREV_THRESHOLD = float(meta.get("prevention_threshold", 0.55))
TRIAGE_THRESHOLD = float(meta.get("triage_threshold", 0.50))

st.info(f"Active thresholds → Prevention: {PREV_THRESHOLD} | Triage: {TRIAGE_THRESHOLD}")

# Load models (can fail if environment mismatch)
try:
    prev_model, triage_model = load_models()
except Exception as e:
    st.error("Model loading failed. This usually means scikit-learn version mismatch or corrupted joblib file.")
    st.exception(e)
    st.stop()

# Load data + dropdowns (cached; should not freeze after first run)
with st.spinner("Loading dataset & preparing dropdown options (first time may take a bit)..."):
    try:
        df = load_data()
        options = build_dropdown_options(df)
    except Exception as e:
        st.error("Dataset loading failed.")
        st.exception(e)
        st.stop()

tab1, tab2 = st.tabs(["Prevention (Before crash)", "Triage (After crash)"])


# =========================
# Tab 1: Prevention
# =========================
with tab1:
    st.subheader("Prevention: Forecast critical risk (leakage-safe)")

    c1, c2, c3 = st.columns(3)
    x = {}

    with c1:
        x["traffic_control_device"] = safe_selectbox("Traffic control device", options.get("traffic_control_device", []))
        x["weather_condition"] = safe_selectbox("Weather condition", options.get("weather_condition", []))
        x["lighting_condition"] = safe_selectbox("Lighting condition", options.get("lighting_condition", []))
        x["roadway_surface_cond"] = safe_selectbox("Road surface condition", options.get("roadway_surface_cond", []))
        x["intersection_related_i"] = safe_selectbox("Intersection related?", options.get("intersection_related_i", []))

    with c2:
        x["first_crash_type"] = safe_selectbox("First crash type", options.get("first_crash_type", []))
        x["crash_type"] = safe_selectbox("Crash type", options.get("crash_type", []))
        x["prim_contributory_cause"] = safe_selectbox("Primary contributory cause", options.get("prim_contributory_cause", []))

    with c3:
        x["trafficway_type"] = safe_selectbox("Trafficway type", options.get("trafficway_type", []))
        x["alignment"] = safe_selectbox("Alignment", options.get("alignment", []))
        x["road_defect"] = safe_selectbox("Road defect", options.get("road_defect", []))
        x["num_units"] = st.number_input("Number of units", min_value=1, max_value=20, value=2)
        x["crash_hour"] = st.slider("Crash hour", 0, 23, 17)
        x["crash_day_of_week"] = st.slider("Day of week (1-7)", 1, 7, 5)
        x["crash_month"] = st.slider("Month (1-12)", 1, 12, 12)

    X = pd.DataFrame([x], columns=PREVENTION_FEATURES)

    if st.button("Predict prevention risk"):
        try:
            p = float(prev_model.predict_proba(X)[:, 1][0])
            label = "HIGH RISK" if p >= PREV_THRESHOLD else "Normal risk"
            st.metric("P(Critical)", f"{p:.3f}")
            if label == "HIGH RISK":
                st.warning(f"{label} (≥ {PREV_THRESHOLD})")
            else:
                st.success(f"{label} (< {PREV_THRESHOLD})")
        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)


# =========================
# Tab 2: Triage
# =========================
with tab2:
    st.subheader("Triage: Dispatch prioritization (no injury leakage)")

    c1, c2, c3 = st.columns(3)
    x = {}

    with c1:
        x["traffic_control_device"] = safe_selectbox("Traffic control device", options.get("traffic_control_device", []), key="tcd")
        x["weather_condition"] = safe_selectbox("Weather condition", options.get("weather_condition", []), key="wc")
        x["lighting_condition"] = safe_selectbox("Lighting condition", options.get("lighting_condition", []), key="lc")
        x["roadway_surface_cond"] = safe_selectbox("Road surface condition", options.get("roadway_surface_cond", []), key="rsc")
        x["damage"] = safe_selectbox("Damage level", options.get("damage", []), key="damage")

    with c2:
        x["first_crash_type"] = safe_selectbox("First crash type", options.get("first_crash_type", []), key="fct")
        x["crash_type"] = safe_selectbox("Crash type", options.get("crash_type", []), key="ct")
        x["prim_contributory_cause"] = safe_selectbox("Primary contributory cause", options.get("prim_contributory_cause", []), key="pcc")
        x["intersection_related_i"] = safe_selectbox("Intersection related?", options.get("intersection_related_i", []), key="int")

    with c3:
        x["trafficway_type"] = safe_selectbox("Trafficway type", options.get("trafficway_type", []), key="tt")
        x["alignment"] = safe_selectbox("Alignment", options.get("alignment", []), key="al")
        x["road_defect"] = safe_selectbox("Road defect", options.get("road_defect", []), key="rd")
        x["num_units"] = st.number_input("Number of units", min_value=1, max_value=20, value=2, key="nu")
        x["crash_hour"] = st.slider("Crash hour", 0, 23, 17, key="hr")
        x["crash_day_of_week"] = st.slider("Day of week (1-7)", 1, 7, 5, key="dow")
        x["crash_month"] = st.slider("Month (1-12)", 1, 12, 12, key="m")

    X = pd.DataFrame([x], columns=TRIAGE_FEATURES_REAL)

    if st.button("Predict triage priority"):
        try:
            p = float(triage_model.predict_proba(X)[:, 1][0])
            label = "PRIORITY RESPONSE" if p >= TRIAGE_THRESHOLD else "Standard response"
            st.metric("P(Critical)", f"{p:.3f}")
            if label == "PRIORITY RESPONSE":
                st.error(f"{label} (≥ {TRIAGE_THRESHOLD})")
            else:
                st.success(f"{label} (< {TRIAGE_THRESHOLD})")
        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)
