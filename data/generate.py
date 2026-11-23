"""Synthetic Building Telemetry and Fault Generator for OpsAgent.

Generates 14 days of 5-minute telemetry for 12 commercial building assets
with 8 injected fault types, 2 false alarm patterns, and ambiguous cases.
Stores data in DuckDB (building.duckdb) and exports evals/ground_truth.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import duckdb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ASSETS = [
    {"asset_id": "CH-1", "name": "Chiller 1", "asset_type": "chiller", "location": "Basement Plant", "model": "Carrier 19XR-500TR", "installed_date": "2020-03-15", "status": "operational"},
    {"asset_id": "CH-2", "name": "Chiller 2", "asset_type": "chiller", "location": "Basement Plant", "model": "Carrier 19XR-500TR", "installed_date": "2020-03-15", "status": "operational"},
    {"asset_id": "AHU-1", "name": "Air Handler 1", "asset_type": "ahu", "location": "Mech Room 1", "model": "Trane ClimateChanger 15k-CFM", "installed_date": "2021-06-20", "status": "operational"},
    {"asset_id": "AHU-2", "name": "Air Handler 2", "asset_type": "ahu", "location": "Mech Room 2", "model": "Trane ClimateChanger 15k-CFM", "installed_date": "2021-06-20", "status": "operational"},
    {"asset_id": "AHU-3", "name": "Air Handler 3", "asset_type": "ahu", "location": "Mech Room 3", "model": "Trane ClimateChanger 18k-CFM", "installed_date": "2021-06-20", "status": "operational"},
    {"asset_id": "AHU-4", "name": "Air Handler 4", "asset_type": "ahu", "location": "Mech Room 4", "model": "Trane ClimateChanger 18k-CFM", "installed_date": "2021-06-20", "status": "operational"},
    {"asset_id": "VAV-101", "name": "VAV Box 101", "asset_type": "vav", "location": "Floor 1 East Zone", "model": "Price SDV-12", "installed_date": "2022-01-10", "status": "operational"},
    {"asset_id": "VAV-102", "name": "VAV Box 102", "asset_type": "vav", "location": "Floor 1 West Zone", "model": "Price SDV-12", "installed_date": "2022-01-10", "status": "operational"},
    {"asset_id": "VAV-201", "name": "VAV Box 201", "asset_type": "vav", "location": "Floor 2 East Zone", "model": "Price SDV-14", "installed_date": "2022-01-10", "status": "operational"},
    {"asset_id": "VAV-202", "name": "VAV Box 202", "asset_type": "vav", "location": "Floor 2 West Zone", "model": "Price SDV-14", "installed_date": "2022-01-10", "status": "operational"},
    {"asset_id": "PUMP-1", "name": "Primary Chilled Water Pump 1", "asset_type": "pump", "location": "Basement Plant", "model": "Armstrong 4300-40HP", "installed_date": "2020-04-01", "status": "operational"},
    {"asset_id": "PUMP-2", "name": "Secondary Chilled Water Pump 2", "asset_type": "pump", "location": "Basement Plant", "model": "Armstrong 4300-50HP", "installed_date": "2020-04-01", "status": "operational"},
]

WORK_ORDER_HISTORY = [
    {"wo_id": "WO-HIST-101", "asset_id": "AHU-2", "title": "Replaced cracked supply fan belt", "root_cause": "failed_fan_belt", "priority": "P1", "created_at": "2026-08-14 09:30:00", "closed_at": "2026-08-14 13:45:00", "resolution_notes": "Installed new 3VX500 belt set, adjusted motor pulley tension."},
    {"wo_id": "WO-HIST-102", "asset_id": "CH-1", "title": "Fixed flare joint leak and recharged R-134a", "root_cause": "chiller_low_refrigerant", "priority": "P2", "created_at": "2026-06-02 11:00:00", "closed_at": "2026-06-03 16:30:00", "resolution_notes": "Recovered remaining charge, replaced Schrader core, leak tested at 150 PSI, weighed in 45 kg R-134a."},
    {"wo_id": "WO-HIST-103", "asset_id": "AHU-1", "title": "Quarterly MERV-13 filter replacement", "root_cause": "clogged_filter", "priority": "P3", "created_at": "2026-09-01 08:00:00", "closed_at": "2026-09-01 10:15:00", "resolution_notes": "Replaced 12 primary 24x24x2 filters. Differential pressure reset to 0.35 in.w.g."},
    {"wo_id": "WO-HIST-104", "asset_id": "PUMP-1", "title": "Cleared suction strainer clogging", "root_cause": "pump_cavitation", "priority": "P1", "created_at": "2026-07-19 14:20:00", "closed_at": "2026-07-19 18:00:00", "resolution_notes": "Strainer basket packed with pipe construction scale. Cleaned and flushed, cavitation eliminated."},
    {"wo_id": "WO-HIST-105", "asset_id": "VAV-101", "title": "Replaced jammed Belimo damper actuator", "root_cause": "vav_damper_stuck", "priority": "P3", "created_at": "2026-05-11 10:00:00", "closed_at": "2026-05-11 12:30:00", "resolution_notes": "Actuator internal nylon gear stripped. Replaced with LM24-SR."},
    {"wo_id": "WO-HIST-106", "asset_id": "CH-2", "title": "Annual tube brushing and leak check", "root_cause": "routine_maintenance", "priority": "P4", "created_at": "2026-04-10 08:00:00", "closed_at": "2026-04-11 17:00:00", "resolution_notes": "Brushed condenser tubes, eddy current test passed."},
    {"wo_id": "WO-HIST-107", "asset_id": "AHU-3", "title": "Cooling coil 2-way valve actuator recalibration", "root_cause": "stuck_cooling_valve", "priority": "P2", "created_at": "2026-09-28 13:10:00", "closed_at": "2026-09-28 15:40:00", "resolution_notes": "Actuator stem lubricated and recalibrated 0-10V travel."},
    {"wo_id": "WO-HIST-108", "asset_id": "PUMP-2", "title": "Laser alignment of pump shaft and motor coupling", "root_cause": "routine_maintenance", "priority": "P3", "created_at": "2026-03-22 09:00:00", "closed_at": "2026-03-22 14:00:00", "resolution_notes": "Realignment reduced vibration to 0.8 mm/s RMS."},
]

SCENARIO_DEFINITIONS = [
    # 8 Fault types x 3 = 24 scenarios
    {"id": "ALM-001", "asset_id": "AHU-1", "type": "stuck_cooling_valve", "p": "P2", "alarm_name": "AHU-1 High Supply Temp Alarm", "desc": "Supply air temp 19.2C exceeds setpoint 13.0C while cooling valve command is 100% open."},
    {"id": "ALM-002", "asset_id": "AHU-2", "type": "stuck_cooling_valve", "p": "P2", "alarm_name": "AHU-2 High Supply Temp Alarm", "desc": "Coil discharge temp 18.8C failing to cool supply duct despite maximum valve command."},
    {"id": "ALM-003", "asset_id": "AHU-3", "type": "stuck_cooling_valve", "p": "P2", "alarm_name": "AHU-3 Cooling Coil Ineffective", "desc": "Cooling valve command 100% open but chilled water delta-T across coil is near 0C."},

    {"id": "ALM-004", "asset_id": "AHU-2", "type": "failed_fan_belt", "p": "P1", "alarm_name": "AHU-2 Supply Fan Loss of Airflow", "desc": "Fan motor power dropped to 0.8 kW while VFD command is 100%; static pressure collapsed."},
    {"id": "ALM-005", "asset_id": "AHU-4", "type": "failed_fan_belt", "p": "P1", "alarm_name": "AHU-4 Fan Drive Disconnect", "desc": "Fan speed 100% commanded, current draw 2.1A (idle motor), zero duct static pressure."},
    {"id": "ALM-006", "asset_id": "AHU-1", "type": "failed_fan_belt", "p": "P1", "alarm_name": "AHU-1 Critical Ventilation Failure", "desc": "Loss of differential static pressure across supply fan with active run status."},

    {"id": "ALM-007", "asset_id": "CH-1", "type": "sensor_drift", "p": "P3", "alarm_name": "CH-1 Evap Leaving Temp Anomaly", "desc": "Leaving water sensor drifted +4.8C above thermowell benchmark; false high-temp signal."},
    {"id": "ALM-008", "asset_id": "AHU-3", "type": "sensor_drift", "p": "P3", "alarm_name": "AHU-3 Supply Temp Sensor Drift", "desc": "Sensor indicates 8.5C while return air and coil conditions indicate actual temp is 14.2C."},
    {"id": "ALM-009", "asset_id": "PUMP-2", "type": "sensor_drift", "p": "P3", "alarm_name": "PUMP-2 Flow Meter Zero Shift", "desc": "Flow sensor reporting 180 GPM when pump VFD is stopped and discharge check valve closed."},

    {"id": "ALM-010", "asset_id": "CH-1", "type": "chiller_low_refrigerant", "p": "P1", "alarm_name": "CH-1 High Compressor Discharge Temp", "desc": "Compressor discharge temp reached 84C with low suction pressure and poor delta-T."},
    {"id": "ALM-011", "asset_id": "CH-2", "type": "chiller_low_refrigerant", "p": "P2", "alarm_name": "CH-2 Evaporator Refrigerant Loss", "desc": "Suction saturation temp -2.5C, high superheat 18K, continuous bubbles in sight glass."},
    {"id": "ALM-012", "asset_id": "CH-1", "type": "chiller_low_refrigerant", "p": "P1", "alarm_name": "CH-1 Refrigerant Circuit B Depletion", "desc": "Rising kW/ton (1.45 kW/ton vs design 0.62) with compressor running at discharge thermal limit."},

    {"id": "ALM-013", "asset_id": "AHU-1", "type": "clogged_filter", "p": "P3", "alarm_name": "AHU-1 High Filter Differential Pressure", "desc": "Filter DP reached 2.1 in.w.g. (threshold 1.8 in.w.g.); supply fan power elevated by 32%."},
    {"id": "ALM-014", "asset_id": "AHU-3", "type": "clogged_filter", "p": "P3", "alarm_name": "AHU-3 Filter Bank Static Pressure Alarm", "desc": "Differential pressure across MERV-13 bank exceeds 1.95 in.w.g."},
    {"id": "ALM-015", "asset_id": "AHU-4", "type": "clogged_filter", "p": "P3", "alarm_name": "AHU-4 Filter Loading Warning", "desc": "Airflow reduced by 25% due to particulate fouling across primary filter bank."},

    {"id": "ALM-016", "asset_id": "VAV-101", "type": "vav_damper_stuck", "p": "P3", "alarm_name": "VAV-101 Zone Temperature Deviation", "desc": "Zone temp 26.8C (setpoint 22.5C); damper command 100% open but measured airflow stuck at 85 CFM."},
    {"id": "ALM-017", "asset_id": "VAV-102", "type": "vav_damper_stuck", "p": "P3", "alarm_name": "VAV-102 Damper Actuator Mechanical Jam", "desc": "Airflow locked at 450 CFM regardless of damper control voltage; overcooling zone to 18.2C."},
    {"id": "ALM-018", "asset_id": "VAV-201", "type": "vav_damper_stuck", "p": "P3", "alarm_name": "VAV-201 Airflow Deficiency", "desc": "Damper position feedback frozen at 10% closed position under continuous cooling call."},

    {"id": "ALM-019", "asset_id": "PUMP-1", "type": "pump_cavitation", "p": "P1", "alarm_name": "PUMP-1 Severe Vibration / Cavitation", "desc": "Vibration sensor reading 5.8 mm/s RMS (threshold 4.5 mm/s) with erratic discharge pressure oscillations."},
    {"id": "ALM-020", "asset_id": "PUMP-2", "type": "pump_cavitation", "p": "P1", "alarm_name": "PUMP-2 Suction Cavitation Alarm", "desc": "Flow rate dropped from 480 GPM to 240 GPM; suction head pressure collapsed below NPSHr."},
    {"id": "ALM-021", "asset_id": "PUMP-1", "type": "pump_cavitation", "p": "P1", "alarm_name": "PUMP-1 Volute Noise and Head Loss", "desc": "Broadband hydraulic vibration spikes and sharp discharge pressure pulsations."},

    {"id": "ALM-022", "asset_id": "VAV-202", "type": "setpoint_misconfiguration", "p": "P4", "alarm_name": "VAV-202 Extreme Cooling Demand", "desc": "Local keypad override set cooling setpoint to 15.0C; damper forced 100% open continuously."},
    {"id": "ALM-023", "asset_id": "AHU-4", "type": "setpoint_misconfiguration", "p": "P4", "alarm_name": "AHU-4 Supply Setpoint Incompatible", "desc": "Supply air setpoint configured to 28.0C instead of standard 13.0C schedule."},
    {"id": "ALM-024", "asset_id": "VAV-102", "type": "setpoint_misconfiguration", "p": "P4", "alarm_name": "VAV-102 Heating/Cooling Deadband Inversion", "desc": "Cooling setpoint set below heating setpoint causing simultaneous reheat and subcooling."},

    # 4 False alarms (is_false_alarm = True)
    {"id": "ALM-025", "asset_id": "AHU-2", "type": "false_alarm_spike", "p": "None", "alarm_name": "AHU-2 Transient Temp Spike", "desc": "Single-sample temperature spike to 29.5C self-resolved back to 13.2C within 10 minutes."},
    {"id": "ALM-026", "asset_id": "VAV-201", "type": "false_alarm_brief_load", "p": "None", "alarm_name": "VAV-201 Door Propped Open Load Surge", "desc": "Brief zone temperature rise during conference room lunch gathering; returned to setpoint in 15 mins."},
    {"id": "ALM-027", "asset_id": "CH-2", "type": "false_alarm_spike", "p": "None", "alarm_name": "CH-2 Pressure Sensor Glitch", "desc": "Discharge pressure sensor signal dropped to zero for 1 sample interval then resumed nominal 145 PSI."},
    {"id": "ALM-028", "asset_id": "PUMP-2", "type": "false_alarm_brief_load", "p": "None", "alarm_name": "PUMP-2 Secondary Loop Valve Hunting", "desc": "Transient flow oscillation while large 3-way valve was cycling during morning warm-up."},

    # 2 Ambiguous cases (root_cause = "unknown")
    {"id": "ALM-029", "asset_id": "AHU-4", "type": "unknown", "p": "None", "alarm_name": "AHU-4 Intermittent Static Deviation", "desc": "Minor static pressure fluctuation with no abnormal power, valve, or filter readings. Inconclusive data."},
    {"id": "ALM-030", "asset_id": "VAV-101", "type": "unknown", "p": "None", "alarm_name": "VAV-101 Sporadic Occupancy Sensor Warning", "desc": "Occasional 0.5C fluctuation with normal damper and airflow response. Unclear root cause."},
]


def generate_baseline_telemetry(
    asset_id: str,
    asset_type: str,
    timestamps: list[datetime.datetime],
    rng: random.Random,
) -> dict[str, list[float]]:
    """Generates 14 days of realistic diurnal telemetry with sensor noise."""
    metrics: dict[str, list[float]] = {}

    for i, ts in enumerate(timestamps):
        # Time of day factors (diurnal cycle: peak 14:00, trough 04:00)
        hour = ts.hour + ts.minute / 60.0
        diurnal = math.sin(2 * math.pi * (hour - 8.0) / 24.0)
        is_occupied = 1.0 if 7.0 <= hour <= 19.0 else 0.2

        if asset_type == "chiller":
            # supply_temp (design ~6.7C / 44F), return_temp (~12.2C / 54F), power_kw (100-350kW), discharge_pressure (140-165 PSI)
            st_sp = 6.7
            st = st_sp + 0.3 * diurnal + rng.gauss(0, 0.15)
            rt = st + 5.5 * is_occupied + rng.gauss(0, 0.2)
            power = 120.0 + 180.0 * is_occupied + rng.gauss(0, 5.0)
            dp = 145.0 + 15.0 * is_occupied + rng.gauss(0, 2.0)
            metrics.setdefault("supply_temp", []).append(round(st, 2))
            metrics.setdefault("return_temp", []).append(round(rt, 2))
            metrics.setdefault("setpoint", []).append(st_sp)
            metrics.setdefault("power_kw", []).append(round(power, 1))
            metrics.setdefault("discharge_pressure", []).append(round(dp, 1))

        elif asset_type == "ahu":
            # supply_temp (13.0C), return_temp (23.0C), fan_speed (30-100%), fan_power_kw (2-15kW), cooling_valve_pos (0-100%), filter_dp (0.3-0.8 in.w.g.)
            sp = 13.0
            valve = max(0.0, min(100.0, 25.0 + 60.0 * is_occupied + rng.gauss(0, 4.0)))
            fan_spd = 40.0 + 55.0 * is_occupied + rng.gauss(0, 3.0)
            fan_pwr = 2.0 + 11.0 * (fan_spd / 100.0) ** 3 + rng.gauss(0, 0.3)
            st = sp + rng.gauss(0, 0.3)
            rt = 22.5 + 1.5 * is_occupied + rng.gauss(0, 0.3)
            fdp = 0.45 + 0.2 * (fan_spd / 100.0) + rng.gauss(0, 0.03)

            metrics.setdefault("supply_temp", []).append(round(st, 2))
            metrics.setdefault("return_temp", []).append(round(rt, 2))
            metrics.setdefault("setpoint", []).append(sp)
            metrics.setdefault("fan_speed", []).append(round(fan_spd, 1))
            metrics.setdefault("fan_power_kw", []).append(round(fan_pwr, 2))
            metrics.setdefault("cooling_valve_pos", []).append(round(valve, 1))
            metrics.setdefault("filter_dp", []).append(round(fdp, 3))

        elif asset_type == "vav":
            # zone_temp (22.5C), setpoint (22.5C), damper_pos (20-100%), airflow_cfm (100-600 CFM)
            sp = 22.5
            zt = sp + 0.5 * diurnal * is_occupied + rng.gauss(0, 0.25)
            damper = 30.0 + 60.0 * is_occupied + rng.gauss(0, 4.0)
            flow = 150.0 + 400.0 * (damper / 100.0) + rng.gauss(0, 12.0)

            metrics.setdefault("zone_temp", []).append(round(zt, 2))
            metrics.setdefault("setpoint", []).append(sp)
            metrics.setdefault("damper_pos", []).append(round(damper, 1))
            metrics.setdefault("airflow_cfm", []).append(round(flow, 1))

        elif asset_type == "pump":
            # power_kw (15-35kW), flow_rate (200-500 GPM), vibration (0.8-2.0 mm/s), head_pressure (45-65 PSI)
            spd = 0.5 + 0.45 * is_occupied
            power = 15.0 + 18.0 * spd + rng.gauss(0, 0.5)
            flow = 220.0 + 260.0 * spd + rng.gauss(0, 8.0)
            vib = 1.1 + 0.4 * spd + rng.gauss(0, 0.08)
            head = 55.0 + 8.0 * spd + rng.gauss(0, 1.2)

            metrics.setdefault("power_kw", []).append(round(power, 2))
            metrics.setdefault("flow_rate", []).append(round(flow, 1))
            metrics.setdefault("vibration", []).append(round(vib, 2))
            metrics.setdefault("head_pressure", []).append(round(head, 1))

    return metrics


def inject_fault_signatures(
    asset_id: str,
    scenario: dict[str, Any],
    timestamps: list[datetime.datetime],
    telemetry_data: dict[str, list[float]],
    start_idx: int,
    end_idx: int,
) -> None:
    """Injects specific telemetry anomalies for a given fault scenario."""
    ftype = scenario["type"]

    if ftype == "stuck_cooling_valve":
        # Valve commanded 100%, but supply temp rises to 18-21C
        if "cooling_valve_pos" in telemetry_data and "supply_temp" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["cooling_valve_pos"][i] = 100.0
                telemetry_data["supply_temp"][i] = round(19.2 + 0.5 * math.sin(i * 0.1), 2)

    elif ftype == "failed_fan_belt":
        # Fan speed commanded 100%, but motor power drops to ~0.7 kW (idle motor spinning with no load)
        if "fan_speed" in telemetry_data and "fan_power_kw" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["fan_speed"][i] = 100.0
                telemetry_data["fan_power_kw"][i] = round(0.75 + 0.05 * math.sin(i * 0.2), 2)
                if "supply_temp" in telemetry_data:
                    telemetry_data["supply_temp"][i] = 22.0

    elif ftype == "sensor_drift":
        # Temperature sensor drifted +5.0C
        target_metric = "supply_temp" if "supply_temp" in telemetry_data else "flow_rate"
        if target_metric in telemetry_data:
            drift_val = 5.0 if "temp" in target_metric else 120.0
            for i in range(start_idx, end_idx):
                telemetry_data[target_metric][i] = round(telemetry_data[target_metric][i] + drift_val, 2)

    elif ftype == "chiller_low_refrigerant":
        # Discharge pressure rises, discharge temp rises, power_kw elevated
        if "discharge_pressure" in telemetry_data and "supply_temp" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["discharge_pressure"][i] = round(195.0 + 8.0 * math.sin(i * 0.1), 1)
                telemetry_data["power_kw"][i] = round(telemetry_data["power_kw"][i] * 1.35, 1)
                telemetry_data["supply_temp"][i] = round(10.2 + 0.4 * math.sin(i * 0.1), 2)

    elif ftype == "clogged_filter":
        # Filter DP exceeds 1.8 in.w.g. (reaches 2.15 in.w.g.), fan power rises
        if "filter_dp" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["filter_dp"][i] = round(2.15 + 0.08 * math.sin(i * 0.2), 3)
                if "fan_power_kw" in telemetry_data:
                    telemetry_data["fan_power_kw"][i] = round(telemetry_data["fan_power_kw"][i] * 1.3, 2)

    elif ftype == "vav_damper_stuck":
        # Damper command 100%, airflow stuck low (< 100 CFM), zone temp overheats to 26.5C
        if "damper_pos" in telemetry_data and "airflow_cfm" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["damper_pos"][i] = 100.0
                telemetry_data["airflow_cfm"][i] = round(75.0 + 8.0 * math.sin(i * 0.2), 1)
                telemetry_data["zone_temp"][i] = round(26.5 + 0.4 * math.sin(i * 0.1), 2)

    elif ftype == "pump_cavitation":
        # Vibration jumps to 5.5-6.2 mm/s, flow drops, head pressure fluctuates
        if "vibration" in telemetry_data and "flow_rate" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["vibration"][i] = round(5.8 + 0.6 * math.sin(i * 0.5), 2)
                telemetry_data["flow_rate"][i] = round(210.0 + 35.0 * math.sin(i * 0.3), 1)
                telemetry_data["head_pressure"][i] = round(38.0 + 12.0 * math.sin(i * 0.4), 1)

    elif ftype == "setpoint_misconfiguration":
        # Setpoint changed to 15.0C or 28.0C
        if "setpoint" in telemetry_data:
            for i in range(start_idx, end_idx):
                telemetry_data["setpoint"][i] = 15.0 if "vav" in asset_id.lower() else 28.0

    elif ftype == "false_alarm_spike":
        # Single spike of 2-3 samples (10-15 mins) then returns to normal
        metric = "supply_temp" if "supply_temp" in telemetry_data else "discharge_pressure"
        for i in range(start_idx, min(start_idx + 3, end_idx)):
            telemetry_data[metric][i] = round(telemetry_data[metric][i] * 1.5, 2)

    elif ftype == "false_alarm_brief_load":
        # Brief 15-minute load bump
        metric = "zone_temp" if "zone_temp" in telemetry_data else "flow_rate"
        for i in range(start_idx, min(start_idx + 4, end_idx)):
            telemetry_data[metric][i] = round(telemetry_data[metric][i] + 2.5, 2)

    elif ftype == "unknown":
        # Minor ambiguous sensor noise (+0.8C or slight flutter) insufficient for diagnosis
        metric = next(iter(telemetry_data.keys()))
        for i in range(start_idx, end_idx):
            telemetry_data[metric][i] = round(telemetry_data[metric][i] + 0.7 * math.sin(i * 0.8), 2)


def generate_building_data(
    db_path: Path,
    ground_truth_path: Path,
    days: int = 14,
    seed: int = 42,
) -> dict[str, Any]:
    """Builds building.duckdb with complete assets, telemetry, alarms, history, and audit log."""
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize 14 days of 5-minute timestamps
    base_time = datetime.datetime(2026, 10, 1, 0, 0, 0)
    total_steps = days * 24 * 12  # 4032 points per metric
    timestamps = [base_time + datetime.timedelta(minutes=5 * i) for i in range(total_steps)]

    # Generate baseline telemetry for each asset
    asset_map = {a["asset_id"]: a for a in ASSETS}
    all_telemetry: dict[str, dict[str, list[float]]] = {}
    for a in ASSETS:
        all_telemetry[a["asset_id"]] = generate_baseline_telemetry(
            asset_id=a["asset_id"],
            asset_type=a["asset_type"],
            timestamps=timestamps,
            rng=rng,
        )

    # Place 30 alarm events throughout the 14 days
    # Each alarm occurs at day 3 through day 13
    alarms_records: list[dict[str, Any]] = []
    ground_truth_records: dict[str, Any] = {}

    for idx, sc in enumerate(SCENARIO_DEFINITIONS):
        alarm_id = sc["id"]
        asset_id = sc["asset_id"]
        # Distribute alarms across timeline
        min_step = min(24, max(1, total_steps // 10))
        max_step = max(min_step + 1, total_steps - 96)
        alarm_step = int(min_step + (idx / len(SCENARIO_DEFINITIONS)) * (max_step - min_step))
        alarm_step = max(0, min(alarm_step, total_steps - 1))
        alarm_time = timestamps[alarm_step]

        # Fault manifests 2 hours before alarm and persists 8 hours
        fault_start_step = max(0, alarm_step - 24)
        fault_end_step = min(total_steps, alarm_step + 96)

        inject_fault_signatures(
            asset_id=asset_id,
            scenario=sc,
            timestamps=timestamps,
            telemetry_data=all_telemetry[asset_id],
            start_idx=fault_start_step,
            end_idx=fault_end_step,
        )

        is_false_alarm = "false_alarm" in sc["type"]
        is_unknown = sc["type"] == "unknown"

        alarms_records.append(
            {
                "alarm_id": alarm_id,
                "asset_id": asset_id,
                "alarm_type": sc["alarm_name"],
                "severity": "CRITICAL" if sc["p"] == "P1" else "WARNING" if sc["p"] == "P2" else "INFO",
                "triggered_at": alarm_time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "OPEN",
                "description": sc["desc"],
            }
        )

        ground_truth_records[alarm_id] = {
            "alarm_id": alarm_id,
            "asset_id": asset_id,
            "asset_type": asset_map[asset_id]["asset_type"],
            "alarm_name": sc["alarm_name"],
            "triggered_at": alarm_time.strftime("%Y-%m-%d %H:%M:%S"),
            "expected_root_cause": "unknown" if is_unknown else ("none" if is_false_alarm else sc["type"]),
            "is_false_alarm": is_false_alarm,
            "expected_priority": sc["p"],
            "required_tools": ["query_telemetry", "get_asset"] if is_false_alarm else ["query_telemetry", "search_runbook", "get_asset"],
            "description": sc["desc"],
        }

    # Connect to DuckDB and create schema
    if db_path.exists():
        db_path.unlink()

    conn = duckdb.connect(str(db_path))

    # 1. Assets table
    conn.execute("""
        CREATE TABLE assets (
            asset_id VARCHAR PRIMARY KEY,
            name VARCHAR,
            asset_type VARCHAR,
            location VARCHAR,
            model VARCHAR,
            installed_date DATE,
            status VARCHAR
        )
    """)
    for a in ASSETS:
        conn.execute("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?)", [
            a["asset_id"], a["name"], a["asset_type"], a["location"], a["model"], a["installed_date"], a["status"]
        ])

    # 2. Alarms table
    conn.execute("""
        CREATE TABLE alarms (
            alarm_id VARCHAR PRIMARY KEY,
            asset_id VARCHAR,
            alarm_type VARCHAR,
            severity VARCHAR,
            triggered_at TIMESTAMP,
            status VARCHAR,
            description VARCHAR
        )
    """)
    for al in alarms_records:
        conn.execute("INSERT INTO alarms VALUES (?, ?, ?, ?, ?, ?, ?)", [
            al["alarm_id"], al["asset_id"], al["alarm_type"], al["severity"], al["triggered_at"], al["status"], al["description"]
        ])

    # 3. Work Order History table
    conn.execute("""
        CREATE TABLE work_order_history (
            wo_id VARCHAR PRIMARY KEY,
            asset_id VARCHAR,
            title VARCHAR,
            root_cause VARCHAR,
            priority VARCHAR,
            created_at TIMESTAMP,
            closed_at TIMESTAMP,
            resolution_notes VARCHAR
        )
    """)
    for wo in WORK_ORDER_HISTORY:
        conn.execute("INSERT INTO work_order_history VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            wo["wo_id"], wo["asset_id"], wo["title"], wo["root_cause"], wo["priority"], wo["created_at"], wo["closed_at"], wo["resolution_notes"]
        ])

    # 4. Telemetry table (bulk insert)
    conn.execute("""
        CREATE TABLE telemetry (
            timestamp TIMESTAMP,
            asset_id VARCHAR,
            metric VARCHAR,
            value DOUBLE,
            unit VARCHAR
        )
    """)

    unit_map = {
        "supply_temp": "degC",
        "return_temp": "degC",
        "zone_temp": "degC",
        "setpoint": "degC",
        "fan_speed": "%",
        "fan_power_kw": "kW",
        "cooling_valve_pos": "%",
        "filter_dp": "in.w.g.",
        "damper_pos": "%",
        "airflow_cfm": "CFM",
        "power_kw": "kW",
        "flow_rate": "GPM",
        "vibration": "mm/s",
        "discharge_pressure": "PSI",
        "head_pressure": "PSI",
    }

    bulk_rows = []
    ts_strings = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps]
    for asset_id, metrics in all_telemetry.items():
        for metric, values in metrics.items():
            unit = unit_map.get(metric, "")
            for i in range(total_steps):
                bulk_rows.append((ts_strings[i], asset_id, metric, values[i], unit))

    import pandas as pd
    df_telemetry = pd.DataFrame(bulk_rows, columns=["timestamp", "asset_id", "metric", "value", "unit"])
    conn.register("df_telemetry", df_telemetry)
    conn.execute("INSERT INTO telemetry SELECT * FROM df_telemetry")
    conn.execute("CREATE INDEX idx_telemetry_asset_time ON telemetry (asset_id, timestamp)")

    # 5. Audit Log table
    conn.execute("""
        CREATE TABLE audit_log (
            log_id VARCHAR PRIMARY KEY,
            timestamp TIMESTAMP,
            caller VARCHAR,
            tool_name VARCHAR,
            args_json VARCHAR,
            status VARCHAR,
            result_summary VARCHAR
        )
    """)

    conn.close()

    # Save Ground Truth JSON
    with ground_truth_path.open("w", encoding="utf-8") as f:
        json.dump(ground_truth_records, f, indent=2)

    logger.info("Database successfully written to %s", db_path)
    logger.info("Ground truth written to %s (%d scenarios)", ground_truth_path, len(ground_truth_records))

    return ground_truth_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic building data.")
    parser.add_argument("--db-path", default="data/building.duckdb")
    parser.add_argument("--gt-path", default="evals/ground_truth.json")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_building_data(
        db_path=Path(args.db_path),
        ground_truth_path=Path(args.gt_path),
        days=args.days,
        seed=args.seed,
    )
