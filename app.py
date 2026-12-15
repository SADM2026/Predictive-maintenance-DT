import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Railway Point Machine Predictive Maintenance", page_icon="🚆", layout="wide")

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
st.caption("Decision Tree Regression | Target: Maintenance_Required (0 = No, 1 = Yes)")
st.info(
    "This application uses sensor and operating-condition inputs. "
    "Serial_Number and Fault_Class are intentionally excluded from prediction."
)

tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch prediction", "Model information"])

with tab_single:
    st.subheader("Enter point machine measurements")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            operational_mode = st.selectbox("Operational mode", ["Idle", "Throwing"])
            season = st.selectbox("Season", ["Peak Summer", "Winter", "Monsoon", "Summer"])
            ambient_temp = st.number_input("Ambient temperature (°C)", value=30.0, step=0.1)
            humidity = st.number_input("Humidity (%)", value=60.0, min_value=0.0, max_value=100.0, step=1.0)
            supply_voltage = st.number_input("Supply voltage (V)", value=110.0, step=0.1)
        with c2:
            inrush_current = st.number_input("Inrush current (A)", value=5.0, min_value=0.0, step=0.1)
            steady_current = st.number_input("Steady-state current (A)", value=3.0, min_value=0.0, step=0.1)
            peak_current = st.number_input("Peak current (A)", value=15.0, min_value=0.0, step=0.1)
            throw_time = st.number_input("Throw time (ms)", value=3000.0, min_value=0.0, step=1.0)
            throw_force = st.number_input("Throw force (kN)", value=5.0, min_value=0.0, step=0.1)
        with c3:
            lock_displacement = st.number_input("Lock displacement (mm)", value=152.0, min_value=0.0, step=0.1)
            track_vibration = st.number_input("Track vibration (Hz)", value=5.0, min_value=0.0, step=0.1)
            acoustic_noise = st.number_input("Acoustic noise (dB)", value=45.0, min_value=0.0, step=0.1)
            motor_temp = st.number_input("Motor temperature (°C)", value=35.0, step=0.1)
            throw_energy = st.number_input("Throw energy (J)", value=1500.0, min_value=0.0, step=1.0)
        submitted = st.form_submit_button("Predict maintenance requirement", type="primary", use_container_width=True)

    if submitted:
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
        input_df = pd.DataFrame([row], columns=FEATURES)
        raw_score = float(model.predict(input_df)[0])
        score = float(np.clip(raw_score, 0.0, 1.0))
        prediction = int(score >= 0.5)
        st.divider()
        st.subheader("Prediction result")
        a, b = st.columns(2)
        a.metric("Predicted maintenance index", f"{score * 100:.1f}/100")
        if prediction == 1:
            b.error("Predictive maintenance is indicated for the point machine.")
        else:
            b.success("Point machine doesn't require predictive maintenance.")
        st.caption("The index is the Decision Tree Regression output scaled to 0–100. It is not a calibrated failure probability.")

with tab_batch:
    st.subheader("Upload a CSV for batch predictions")
    st.write("Upload a CSV containing the 15 model input columns listed below. Extra columns such as Serial_Number, Fault_Class and Maintenance_Required are ignored.")
    st.code(", ".join(FEATURES))
    uploaded = st.file_uploader("Choose input CSV", type=["csv"], key="batch_csv")
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            predictions = model.predict(batch[FEATURES])
            batch["Predicted_Maintenance_Index"] = np.clip(predictions, 0, 1) * 100
            batch["Predicted_Maintenance_Required"] = (predictions >= 0.5).astype(int)
            st.dataframe(batch.head(100), use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                data=batch.to_csv(index=False).encode("utf-8"),
                file_name="point_machine_predictions.csv",
                mime="text/csv"
            )

with tab_about:
    st.subheader("Model details")
    st.markdown("""
    - Algorithm: DecisionTreeRegressor
    - Target: `Maintenance_Required`
    - Positive class: `1` (maintenance required)
    - Negative class: `0` (maintenance not required)
    - Decision threshold: 0.5
    - Excluded columns: `Serial_Number`, `Fault_Class`
    - Input features: 15 sensor and operating-condition variables

    **Important:** `Fault_Class` is excluded because it directly maps to the target in the supplied dataset and would cause target leakage. Results on this dataset should be validated using independent operational data before field use.
    """)
