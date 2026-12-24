# Air Handling Unit (AHU) Troubleshooting Runbook

## Section 1: Stuck Cooling Valve (stuck_cooling_valve)
- **Symptoms**: Supply air temperature remains significantly above setpoint (e.g., > 18°C when setpoint is 13°C) despite cooling valve command reporting 100% open.
- **Verification Steps**:
  1. Inspect physical valve actuator stem position versus analog 0-10V control command.
  2. Measure chilled water delta-T across cooling coil. Zero delta-T confirms valve is physically closed/stuck.
- **Resolution Procedure**:
  1. Lockout/tagout chilled water coil isolation valves.
  2. Inspect valve linkage, free mechanical binding, and test actuator with manual calibration stroke.
  3. Replace faulty electric actuator or valve body if seized.
  4. Priority: P2.

## Section 2: Failed Fan Belt (failed_fan_belt)
- **Symptoms**: Supply fan command is 100%, but motor electrical power (kW) drops to near idle (< 1.5 kW), and supply duct static pressure drops to zero.
- **Verification Steps**:
  1. Check VFD output current and verify motor is spinning without mechanical load.
  2. Open fan section access door and visually verify broken or thrown drive belt.
- **Resolution Procedure**:
  1. Isolate motor disconnect switch.
  2. Remove broken belt remnants, check pulley alignment and bearing play.
  3. Install matched set of cogged V-belts and tension to manufacturer deflection specification.
  4. Priority: P1 (critical loss of ventilation).

## Section 3: Clogged Filter (clogged_filter)
- **Symptoms**: Filter differential pressure sensor (filter_dp) exceeds 1.8 in.w.g. (450 Pa), accompanied by increased fan motor power consumption.
- **Verification Steps**:
  1. Check static pressure drop across primary and secondary filter banks.
  2. Visually inspect pre-filters for particulate loading or collapse.
- **Resolution Procedure**:
  1. Shut down AHU via BAS interface.
  2. Replace complete filter bank with MERV-13 rated pleats.
  3. Reset filter run hours counter in maintenance portal.
  4. Priority: P3.

## Section 4: Supply Air Temperature Sensor Drift (sensor_drift)
- **Symptoms**: Supply air temperature sensor reports unrealistic offset (e.g., > 2.5°C divergence from calibrated hand-held probe or mixed/coil conditions) while coil valve, fan speed, and return air remain steady.
- **Verification Steps**:
  1. Compare BAS supply duct averaging sensor against a NIST-calibrated inline reference thermometer.
  2. Measure thermistor loop resistance (10k Type II/III or PT1000) and verify shielded cable termination.
- **Resolution Procedure**:
  1. Apply software offset calibration in BAS only if drift is stable and < 2.0°C.
  2. Replace drifting duct temperature probe if offset exceeds 2.5°C or exhibits erratic jumps.
  3. Confirm control loop re-stabilizes within +/- 0.5°C of setpoint before closing work order.
  4. Priority: P3.

## Section 5: Setpoint Misconfiguration (setpoint_misconfiguration)
- **Symptoms**: Supply air temperature setpoint deviates from the standard occupied schedule (12.5°C–14.0°C), such as an operator override left at 28°C or 8°C, or inverted economizer/cooling reset curve.
- **Verification Steps**:
  1. Audit recent BAS schedule overrides, temporary operator commands, and OAT reset table parameters.
  2. Confirm no physical actuator or fan fault is present while unit tracks the incorrect setpoint.
- **Resolution Procedure**:
  1. Restore standard occupied supply air temperature setpoint (13.0°C) and clear expired manual overrides.
  2. Restrict override write privileges to Manager/Administrator roles and re-enable automatic reset schedule.
  3. Priority: P4.
