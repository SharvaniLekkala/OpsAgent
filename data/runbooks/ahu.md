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
