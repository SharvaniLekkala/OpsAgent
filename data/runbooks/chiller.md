# Chiller Troubleshooting Runbook

## Section 1: Low Refrigerant Charge (chiller_low_refrigerant)
- **Symptoms**: Elevated compressor discharge temperature (> 75°C / 167°F), reduced evaporator approach, compressor operating at high kW/ton with inadequate chilled water temperature drop.
- **Verification Steps**:
  1. Inspect sight glass for continuous bubbling under full load.
  2. Check suction superheat and liquid subcooling against manufacturer design curves.
  3. Query historical discharge pressure and temperature telemetry over the past 48 hours.
- **Resolution Procedure**:
  1. Dispatch certified HVAC technician with refrigerant recovery equipment.
  2. Perform electronic leak detection around flange gaskets, relief valves, and shaft seals.
  3. Repair verified leak source, evacuate circuit to 500 microns, and weigh in factory-specified charge.
  4. Priority: P1 if single chiller facility, P2 if N+1 redundancy available.

## Section 2: Sensor Drift (sensor_drift)
- **Symptoms**: Discrepancy between chiller control panel temperature and independent calibrated thermowell probe (> 2.0°C difference).
- **Verification Steps**:
  1. Compare supply and return temperature sensors against secondary inline temperature wells.
  2. Check sensor wiring resistance against PT1000/10k thermistor resistance tables.
- **Resolution Procedure**:
  1. Recalibrate thermistor offset in building automation system.
  2. If sensor drift exceeds 3°C, replace immersion temperature well sensor.
  3. Priority: P3.

## Section 3: High-Pressure Safety Lockout & Escalation (escalation_lockout)
- **Symptoms**: Chiller trips offline on repeated high head pressure, oil pressure differential fault, or ambiguous multi-sensor failure where root cause cannot be isolated from telemetry alone.
- **Verification Steps**:
  1. Confirm condenser water pump flow, cooling tower fan staging, and approach temperature.
  2. Review alarm sequence log for oil temperature/pressure excursions or flow-switch chatter.
- **Resolution Procedure**:
  1. Do NOT repeatedly reset safety lockouts remotely; escalate immediately to onsite plant engineer.
  2. Document all active fault codes and request human-approved P1 emergency inspection if plant redundancy is lost.
  3. Verify condenser tubes and strainers before authorizing supervised restart.
  4. Priority: P1 (safety escalation — requires onsite verification).
