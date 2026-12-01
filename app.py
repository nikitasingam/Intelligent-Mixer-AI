
import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------
# 1. LOAD MODEL FILES
# -------------------------------

MODEL_DIR = "/content/models"

model = joblib.load(f"{MODEL_DIR}/intelligent_mixer_rf_v5.pkl")
preprocessor = joblib.load(f"{MODEL_DIR}/intelligent_mixer_preprocessor_v5.pkl")
config = joblib.load(f"{MODEL_DIR}/model_config_v5.pkl")

FEATURES = config["features"]
THRESHOLD = config["threshold"]
PRESSURE_REFERENCE = config["normal_pressure_reference"]

# -------------------------------
# 2. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Intelligent Mixer AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Intelligent Mixer AI")
st.caption("Industrial Sensor Monitoring & Predictive Maintenance Prototype")

st.divider()

# -------------------------------
# 3. SESSION HISTORY
# -------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# -------------------------------
# 4. SENSOR INPUTS
# -------------------------------

st.subheader("🔧 Equipment Sensor Monitoring")

col1, col2 = st.columns(2)

with col1:

    equipment_id = st.selectbox(
        "Equipment ID",
        ["EQ-001", "EQ-002", "EQ-003", "EQ-004", "EQ-005"]
    )

    operating_mode = st.selectbox(
        "Operating Mode",
        ["normal", "high_load", "idle", "cooldown", "startup"]
    )

    temperature_c = st.number_input("Temperature (°C)", value=100.0)
    vibration_mm_s = st.number_input("Vibration (mm/s)", value=0.25)
    pressure_kpa = st.number_input("Pressure (kPa)", value=150.0)
    motor_rpm = st.number_input("Motor RPM", value=2950.0)
    flow_rate_lpm = st.number_input("Flow Rate (L/min)", value=44.0)
    power_consumption_kw = st.number_input("Power Consumption (kW)", value=49.0)

with col2:

    coolant_temp_c = st.number_input("Coolant Temperature (°C)", value=95.0)
    acoustic_level_db = st.number_input("Acoustic Level (dB)", value=73.0)
    oil_viscosity_cst = st.number_input("Oil Viscosity (cSt)", value=60.0)
    humidity_pct = st.number_input("Humidity (%)", value=45.0)
    ambient_temp_c = st.number_input("Ambient Temperature (°C)", value=25.0)
    equipment_age_hours = st.number_input("Equipment Age (hours)", value=5000.0)
    hours_since_maintenance = st.number_input(
        "Hours Since Maintenance", value=100.0
    )

# -------------------------------
# 5. PREDICTION
# -------------------------------

if st.button("🔍 Analyze Equipment", type="primary"):

    pressure_deviation = pressure_kpa - PRESSURE_REFERENCE

    sensor_data = {
        "equipment_id": equipment_id,
        "operating_mode": operating_mode,
        "temperature_c": temperature_c,
        "vibration_mm_s": vibration_mm_s,
        "pressure_kpa": pressure_kpa,
        "motor_rpm": motor_rpm,
        "flow_rate_lpm": flow_rate_lpm,
        "power_consumption_kw": power_consumption_kw,
        "coolant_temp_c": coolant_temp_c,
        "acoustic_level_db": acoustic_level_db,
        "oil_viscosity_cst": oil_viscosity_cst,
        "humidity_pct": humidity_pct,
        "ambient_temp_c": ambient_temp_c,
        "equipment_age_hours": equipment_age_hours,
        "hours_since_maintenance": hours_since_maintenance,
        "pressure_deviation": pressure_deviation
    }

    input_df = pd.DataFrame([sensor_data])[FEATURES]

    processed_data = preprocessor.transform(input_df)

    probability = float(model.predict_proba(processed_data)[0][1])

    prediction = (
        "ANOMALY"
        if probability >= THRESHOLD
        else "NORMAL"
    )

    # Save prediction history
    st.session_state.prediction_history.append({
        "Equipment": equipment_id,
        "Prediction": prediction,
        "Anomaly Probability (%)": round(probability * 100, 2),
        "Temperature (°C)": temperature_c,
        "Vibration (mm/s)": vibration_mm_s,
        "Pressure (kPa)": pressure_kpa,
        "Operating Mode": operating_mode
    })

    # -------------------------------
    # 6. RESULTS
    # -------------------------------

    st.divider()
    st.subheader("📊 Equipment Analysis Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == "ANOMALY":
            st.error("⚠️ Potential Anomaly Detected")
        else:
            st.success("✅ Equipment Classified as Normal")

    with result_col2:

        st.metric(
            "Anomaly Probability",
            f"{probability:.2%}"
        )

        st.metric(
            "Decision Threshold",
            f"{THRESHOLD:.0%}"
        )

    # Probability visualization
    st.write("### Anomaly Probability")

    probability_df = pd.DataFrame({
        "Category": ["Anomaly Probability", "Remaining Probability"],
        "Probability": [
            probability * 100,
            (1 - probability) * 100
        ]
    })

    st.bar_chart(
        probability_df.set_index("Category")
    )

    # -------------------------------
    # 7. SENSOR SNAPSHOT
    # -------------------------------

    st.write("### 📈 Sensor Readings Snapshot")

    sensor_snapshot = pd.DataFrame({
        "Sensor": [
            "Temperature",
            "Vibration",
            "Pressure",
            "Motor RPM",
            "Flow Rate",
            "Power Consumption",
            "Coolant Temperature",
            "Acoustic Level"
        ],
        "Reading": [
            temperature_c,
            vibration_mm_s,
            pressure_kpa,
            motor_rpm,
            flow_rate_lpm,
            power_consumption_kw,
            coolant_temp_c,
            acoustic_level_db
        ]
    })

    st.dataframe(
        sensor_snapshot,
        use_container_width=True,
        hide_index=True
    )

# -------------------------------
# 8. PREDICTION HISTORY
# -------------------------------

st.divider()

st.subheader("🕒 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.write("### Prediction Probability History")

    st.line_chart(
        history_df["Anomaly Probability (%)"]
    )

    csv_data = history_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Prediction History",
        data=csv_data,
        file_name="intelligent_mixer_prediction_history.csv",
        mime="text/csv"
    )

else:

    st.info("No predictions recorded in this session yet.")

# -------------------------------
# 9. FOOTER
# -------------------------------

st.divider()

st.caption(
    "Intelligent Mixer AI | Random Forest V5 | "
    "Synthetic Industrial Sensor Dataset"
)

st.caption(
    "This is an experimental prototype and is not a "
    "validated industrial safety or maintenance system."
)
