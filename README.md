# Railway Point Machine Predictive Maintenance — Decision Tree Regression

## Files
- `app.py`: Streamlit application
- `decision_tree_regressor.sav`: fitted preprocessing + DecisionTreeRegressor pipeline
- `requirements.txt`: pinned dependencies

## Deploy
1. Upload all three files to the root of your GitHub repository.
2. In Streamlit Community Cloud, select `app.py` as the main file.
3. Select Python 3.12 if the deployment settings allow choosing a Python version.
4. Deploy/reboot the application.

## Model inputs
Operational_Mode, Season, Ambient_Temp_C, Humidity_Pct, Supply_Voltage_V,
Inrush_Current_A, Steady_State_Current_A, Peak_Current_A, Throw_Time_ms,
Throw_Force_kN, Lock_Displacement_mm, Track_Vibration_Hz,
Acoustic_Noise_dB, Motor_Temp_C, Throw_Energy_Joules.

`Serial_Number` and `Fault_Class` are excluded. `Fault_Class` directly maps to
`Maintenance_Required` in the supplied dataset, so using it would cause target leakage.

The displayed index is the Decision Tree Regression output scaled to 0–100,
not a calibrated failure probability. Validate with independent operational data
before using for maintenance decisions.
