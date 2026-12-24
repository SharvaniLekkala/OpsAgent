# Chilled Water Pump Troubleshooting Runbook

## Section 1: Pump Cavitation (pump_cavitation)
- **Symptoms**: Loud gravel-like rattling noise in pump volute, erratic water flow rate (GPM), fluctuating suction/discharge head pressure, and severe high-frequency vibration (> 4.5 mm/s RMS).
- **Verification Steps**:
  1. Check suction line pressure gauge and compare Net Positive Suction Head Available (NPSHa) against pump curve NPSHr.
  2. Inspect suction triple-duty valve and suction strainer differential pressure.
- **Resolution Procedure**:
  1. Switch lead pump to lag standby pump immediately to prevent impeller pitting.
  2. Isolate pump, clean clogged suction basket strainer of debris or scale buildup.
  3. Verify expansion tank air bladder pre-charge and system static fill pressure.
  4. Priority: P1 (impeller failure prevention).

## Section 2: Sensor Calibration / Drift (sensor_drift)
- **Symptoms**: Flow meter or pressure transmitter reads nonzero value when pump is unpowered and isolated with valves closed.
- **Verification Steps**:
  1. Zero differential pressure transmitter with equalizing manifold bypass open.
  2. Check 4-20mA loop current with calibrated multimeter.
- **Resolution Procedure**:
  1. Zero and span calibrated pressure transmitter.
  2. Replace damaged sensing diaphragm if zero shift exceeds 5% of full scale.
  3. Priority: P3.

## Section 3: Mechanical Seal, Isolation & Preventive Maintenance (pm_isolation)
- **Symptoms**: Weeping around mechanical shaft seal, elevated bearing housing temperature (> 65°C), or scheduled quarterly inspection before peak cooling season.
- **Verification Steps**:
  1. Verify pump motor amperage stays within nameplate FLA under normal differential head.
  2. Inspect seal flush line, coupling alignment, and vibration baseline (< 2.5 mm/s RMS).
- **Resolution Procedure**:
  1. Transfer flow to standby lag pump and perform electrical lockout/tagout plus suction/discharge isolation.
  2. Drain casing safely, replace worn mechanical seal or coupling elastomers, and vent air prior to restart.
  3. Log post-maintenance vibration and pressure baselines in the CMMS work order history.
  4. Priority: P3.
