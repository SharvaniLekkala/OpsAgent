# Design Decisions (DECISIONS.md)

This log records architecture choices, simplifications, and design decisions for OpsAgent.

## Phase 1: Simulation & Data Generation
- **Assets**: 12 assets across 4 classes:
  - 2 Chillers: `CH-1`, `CH-2` (Central Plant)
  - 4 AHUs: `AHU-1` (Floor 1), `AHU-2` (Floor 2), `AHU-3` (Floor 3), `AHU-4` (Floor 4)
  - 4 VAVs: `VAV-101`, `VAV-102` (Floor 1 East/West), `VAV-201`, `VAV-202` (Floor 2 East/West)
  - 2 Pumps: `PUMP-1` (Primary Chilled Water), `PUMP-2` (Secondary Chilled Water)
- **Time Range**: 14 days of 5-minute telemetry (4,032 steps per asset metric).
- **Fault Types (8 known + 2 false alarm patterns + unknown/ambiguous)**:
  1. `stuck_cooling_valve`: High supply temp despite 100% cooling valve command.
  2. `failed_fan_belt`: Fan command 100%, but motor power drops to near zero and airflow collapses.
  3. `sensor_drift`: Temperature sensor reads artificially high/low (+5°C bias).
  4. `chiller_low_refrigerant`: High compressor discharge temperature, low delta-T, elevated kW/ton.
  5. `clogged_filter`: Differential pressure exceeds 1.8 in.w.g.; elevated fan power.
  6. `vav_damper_stuck`: Zone temperature out of comfort bounds while damper is physically jammed.
  7. `pump_cavitation`: Low flow rate, unstable head pressure, and high vibration spikes (> 4.5 mm/s).
  8. `setpoint_misconfiguration`: Setpoint set to erratic value (e.g. 15°C or 30°C).
  - `false_alarm_spike`: Transient sensor reading spike that self-resolves within 15 minutes.
  - `false_alarm_brief_load`: Short burst of load (e.g., door propped open) that clears without fault.
  - `unknown`: Ambiguous sensor noise where no conclusive root cause can be isolated.

## Phase 2: MCP Server & Tool Governance
- **FastMCP Protocol**: Standard MCP protocol tools over JSON-RPC.
- **Server-Side Write Gate**: The write tool `create_work_order` checks `approval_token` cryptographically or against an in-memory/DB token store. If the token is missing or forged, the server strictly refuses execution with HTTP/RPC error status.
- **Audit Logging**: Every read and write tool call appends to `audit_log` with timestamp, caller, tool_name, serialized args, and status.

## Phase 3: Agent Architecture (LangGraph)
- **Single Agent Workflow**: StateGraph with explicit checkpoints:
  `investigate -> diagnose -> check_false_alarm -> draft_work_order -> human_approval (interrupt) -> execute_work_order`.
- **Interrupt & Resumption**: `interrupt()` yields control to the human approval step. When approved, a cryptographic token is signed and injected into the state for `create_work_order`.
- **Checkpointer**: Persistent SQLite checkpointer (`SqliteSaver`) at `checkpoints/opsagent.sqlite`.
