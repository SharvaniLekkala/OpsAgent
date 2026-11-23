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
