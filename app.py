import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Railway Point Machine Predictive Maintenance", page_icon="🚆", layout="wide", initial_sidebar_state="expanded")
MODEL_PATH = Path(__file__).parent / "decision_tree_regressor.sav"
FEATURES = [
    "Operational_Mode", "Season", "Ambient_Temp_C", "Humidity_Pct",
    "Supply_Voltage_V", "Inrush_Current_A", "Steady_State_Current_A",
    "Peak_Current_A", "Throw_Time_ms", "Throw_Force_kN",
    "Lock_Displacement_mm", "Track_Vibration_Hz", "Acoustic_Noise_dB",
    "Motor_Temp_C", "Throw_Energy_Joules"
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
st.title("🚆 Railway Point Machine Predictive Maintenance")
st.caption("Decision Tree Regression Model")

# All single-machine inputs are arranged in the left sidebar.
with st.sidebar:
    st.header("⚙️ Point Machine Inputs")
    st.caption("Enter operating conditions and sensor measurements.")
    operational_mode = st.selectbox("Operational mode", ["Idle", "Throwing"])
    season = st.selectbox("Season", ["Peak Summer", "Winter", "Monsoon", "Summer"])
    st.markdown("**Environmental conditions**")
    ambient_temp = st.number_input("Ambient temperature (°C)", value=30.0, step=0.1)
    humidity = st.number_input("Humidity (%)", value=60.0, min_value=0.0, max_value=100.0, step=1.0)
    st.markdown("**Electrical measurements**")
    supply_voltage = st.number_input("Supply voltage (V)", value=110.0, step=0.1)
    inrush_current = st.number_input("Inrush current (A)", value=5.0, min_value=0.0, step=0.1)
    steady_current = st.number_input("Steady-state current (A)", value=3.0, min_value=0.0, step=0.1)
    peak_current = st.number_input("Peak current (A)", value=15.0, min_value=0.0, step=0.1)
    motor_temp = st.number_input("Motor temperature (°C)", value=35.0, step=0.1)
    st.markdown("**Mechanical and condition measurements**")
    throw_time = st.number_input("Throw time (ms)", value=3000.0, min_value=0.0, step=1.0)
    throw_force = st.number_input("Throw force (kN)", value=5.0, min_value=0.0, step=0.1)
    lock_displacement = st.number_input("Lock displacement (mm)", value=152.0, min_value=0.0, step=0.1)
    track_vibration = st.number_input("Track vibration (Hz)", value=5.0, min_value=0.0, step=0.1)
    acoustic_noise = st.number_input("Acoustic noise (dB)", value=45.0, min_value=0.0, step=0.1)
    throw_energy = st.number_input("Throw energy (J)", value=1500.0, min_value=0.0, step=1.0)
    predict_clicked = st.button("🔍 Predict Maintenance", type="primary", use_container_width=True)

row = {
    "Operational_Mode": operational_mode, "Season": season,
    "Ambient_Temp_C": ambient_temp, "Humidity_Pct": humidity,
    "Supply_Voltage_V": supply_voltage, "Inrush_Current_A": inrush_current,
    "Steady_State_Current_A": steady_current, "Peak_Current_A": peak_current,
    "Throw_Time_ms": throw_time, "Throw_Force_kN": throw_force,
    "Lock_Displacement_mm": lock_displacement, "Track_Vibration_Hz": track_vibration,
    "Acoustic_Noise_dB": acoustic_noise, "Motor_Temp_C": motor_temp,
    "Throw_Energy_Joules": throw_energy
}

main_col, summary_col = st.columns([1.7, 1])
with main_col:
    st.subheader("Predictive Maintenance Assessment")
    if predict_clicked:
        input_df = pd.DataFrame([row], columns=FEATURES)
        raw_score = float(model.predict(input_df)[0])
        score = float(np.clip(raw_score, 0.0, 1.0))
        prediction = int(score >= 0.5)
        st.divider()
        st.subheader("Prediction Result")
        st.metric("Predicted Maintenance Requirement Index", f"{score * 100:.1f}%")
        if prediction == 1:
            st.error("Predictive maintenance is indicated for the point machine.")
        else:
            st.success("Point machine doesn't require predictive maintenance.")
        st.progress(score)
        st.caption("The index is the Decision Tree Regression output scaled to 0–100; it is not a calibrated failure probability.")
    else:
        st.info("Enter measurements in the left panel and select Predict Maintenance.")

with summary_col:
    st.subheader("Current Input Summary")
    summary = pd.DataFrame([
        ["Operational mode", operational_mode], ["Season", season],
        ["Ambient temperature", f"{ambient_temp:.1f} °C"], ["Humidity", f"{humidity:.1f}%"],
        ["Supply voltage", f"{supply_voltage:.1f} V"], ["Inrush current", f"{inrush_current:.1f} A"],
        ["Steady-state current", f"{steady_current:.1f} A"], ["Peak current", f"{peak_current:.1f} A"],
        ["Motor temperature", f"{motor_temp:.1f} °C"], ["Throw time", f"{throw_time:.1f} ms"],
        ["Throw force", f"{throw_force:.1f} kN"], ["Lock displacement", f"{lock_displacement:.1f} mm"],
        ["Track vibration", f"{track_vibration:.1f} Hz"], ["Acoustic noise", f"{acoustic_noise:.1f} dB"],
        ["Throw energy", f"{throw_energy:.1f} J"]
    ], columns=["Parameter", "Value"])
    st.dataframe(summary, hide_index=True, use_container_width=True, height=540)

st.divider()
with st.expander("Batch prediction (CSV)"):
    st.write("Upload a CSV containing the 15 model input columns. Extra columns are ignored.")
    st.code(", ".join(FEATURES))
    uploaded = st.file_uploader("Choose input CSV", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            raw_predictions = model.predict(batch[FEATURES])
            batch["Predicted_Maintenance_Index"] = np.clip(raw_predictions, 0, 1) * 100
            batch["Predicted_Maintenance_Required"] = (raw_predictions >= 0.5).astype(int)
            st.dataframe(batch.head(100), use_container_width=True)
            st.download_button("Download predictions CSV", data=batch.to_csv(index=False).encode("utf-8"), file_name="point_machine_predictions.csv", mime="text/csv")

with st.expander("Model information"):
    st.markdown("""
    - **Algorithm:** Decision Tree Regression
    - **Target:** `Maintenance_Required`
    - **Positive class:** 1 (maintenance required)
    - **Negative class:** 0 (maintenance not required)
    - **Decision threshold:** 0.5
    - **Input variables:** 15 sensor and operating-condition measurements
    - **Model index:** Regression output scaled to 0–100; not a calibrated failure probability.
    """)
