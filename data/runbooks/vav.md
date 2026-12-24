# Variable Air Volume (VAV) Terminal Runbook

## Section 1: Stuck Airflow Damper (vav_damper_stuck)
- **Symptoms**: Zone temperature deviates from setpoint by > 3°C; airflow sensor reads near minimum (or fixed value) despite damper position command changing from 0% to 100%.
- **Verification Steps**:
  1. Inspect actuator drive shaft and mechanical damper blade linkage above ceiling tile.
  2. Perform electronic stroke test from DDC controller override menu.
- **Resolution Procedure**:
  1. Clear any foreign duct obstruction or thermal insulation impingement.
  2. Replace stripped planetary gear actuator motor.
  3. Calibrate flow pickup cross-sensor differential pressure.
  4. Priority: P3.

## Section 2: Setpoint Misconfiguration (setpoint_misconfiguration)
- **Symptoms**: Zone temperature alarm triggered due to conflicting or impossible user-entered temperature setpoint (e.g., setpoint < 16°C or > 28°C, or cooling setpoint lower than heating setpoint).
- **Verification Steps**:
  1. Audit recent user wall sensor override changes in BAS audit history.
  2. Verify schedule occupancy mode and deadband settings.
- **Resolution Procedure**:
  1. Revert zone cooling setpoint to building standard (22.5°C / 72.5°F) with 1.5°C deadband.
  2. Lock keypad or restrict local wall sensor adjustability limits.
  3. Priority: P4.

## Section 3: Zone Sensor Drift & Simultaneous Reheat Conflict (sensor_drift)
- **Symptoms**: Wall thermostat drifts > 2.0°C from actual zone air temperature, or conflicting cooling/heating deadband causes simultaneous reheat valve opening and high primary cooling airflow.
- **Verification Steps**:
  1. Measure true occupied zone temperature at thermostat height using a calibrated reference meter.
  2. Inspect hot-water reheat valve command, discharge air temp, and cooling/heating deadband margin (>= 1.5°C).
- **Resolution Procedure**:
  1. Recalibrate thermostat offset or replace failing wall temperature sensor module.
  2. Enforce minimum deadband separation between cooling and heating setpoints in the DDC controller.
  3. Verify zero simultaneous heating and cooling for 30 minutes under steady occupancy.
  4. Priority: P3.
