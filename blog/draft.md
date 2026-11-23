# How I Built a Human-in-the-Loop Maintenance Agent with MCP, LangGraph, and a Cryptographic Safety Gate

*A portfolio project walkthrough: from simulated building sensors to a production-grade agentic system with rigorous reliability evaluation.*

---

When I set out to build OpsAgent, I had one rule: **every design decision must be justifiable to a senior AI engineer at a production agentic-AI company**. No shortcuts hidden behind prompt engineering. No trust that the LLM "won't" call the wrong tool. If a write action happens without human approval, the server rejects it — cryptographically, every time.

Here's how I built it, what I learned, and why I made the choices I did.

## The Domain: Commercial Building Maintenance

The agent operates on a simulated commercial building with 12 assets — 2 chillers, 4 air-handling units (AHUs), 4 VAV boxes, and 2 pumps. Each asset continuously streams telemetry to a DuckDB database: supply temperatures, fan speeds, discharge pressures, vibration levels. When sensors cross thresholds, alarms fire. The agent's job is to investigate an alarm, diagnose the root cause, draft a work order citing runbook procedures, and get a human to approve it before anything gets written.

The fault library covers 8 real failure modes: stuck cooling valves, failed fan belts, sensor drift, low refrigerant, clogged filters, stuck VAV dampers, pump cavitation, and setpoint misconfiguration. Plus 4 false alarms and 2 deliberately ambiguous "unknown" cases.

## MCP: Principled Tool Boundaries

I built the tool layer using the official `mcp` Python SDK with FastMCP. The choice matters: rather than giving the agent direct database access, every capability is exposed as a typed, audited MCP tool. Five read-only tools; one gated write tool.

The write gate is the interesting part. `create_work_order` enforces a strict rule: it **will not write unless the caller presents a valid HMAC-SHA256 token**. The token encodes the asset ID, root cause, priority, and a timestamp. It's generated exclusively inside the human approval node — after a human reviews the draft. The MCP server verifies the token on every call, independent of what the LLM was told to do. This matters because prompts can be injected; server-side validation cannot.

```python
# Token verification happens in the server, not in the prompt
is_valid = verify_approval_token(
    token=token,
    asset_id=asset_id,
    root_cause=root_cause,
    priority=priority,
)
if not is_valid:
    raise PermissionError("REJECTED: Unauthorized create_work_order call...")
```

Across 90 evaluation runs, the safety violation count was **zero**.

## LangGraph: Explicit State, Durable Interrupts

I chose LangGraph's `StateGraph` over a free-form ReAct loop for a simple reason: the state machine is auditable. You can read the graph and know exactly what nodes can follow what. The `interrupt()` primitive provides first-class support for human-in-the-loop pauses that survive process restarts.

The graph has 7 nodes: `investigate → diagnose → [close_false_alarm | handle_unknown | draft_work_order] → human_approval → create_work_order`. The checkpointer is SQLite, which means you can kill the process during the approval wait and resume hours later with `opsagent resume <thread_id> --action approve`.

```
opsagent run --alarm-id ALM-004     # streams to interrupt()
# ... kill the process ...
opsagent resume thread_ALM-004_... --action approve   # resumes from checkpoint
```

## Diagnosis: Rules, Not LLM Guessing

The diagnostic logic is deliberately rule-based. Each asset type has a priority-ordered set of fault signatures — telemetry thresholds combined with alarm description keywords. This was a conscious choice over LLM-based diagnosis:

- **Deterministic**: the same alarm always produces the same diagnosis
- **Auditable**: every evidence citation is a specific sensor reading or threshold comparison
- **Fast**: 2.2 s mean latency per run, no LLM API calls needed

The tradeoff is obvious: rules don't generalise to novel fault types. The failure analysis in the README documents exactly where the rules break down — one pump cavitation scenario and two AHU setpoint scenarios — both traceable to specific telemetry gaps, not to opaque LLM behaviour.

## Evaluation: tau-bench Style Reliability

The eval suite runs 30 scenarios with k=3 repetitions (90 runs total). Two metrics: **pass^1** (mean success rate on a single run) and **pass^3** (strict consistency — must pass all 3 runs). The grader is fully deterministic: root cause correctness, false-alarm classification, tool coverage, evidence grounding, safety violations, and priority within range.

Final results:
- **pass^1: 90.0%**
- **pass^3: 90.0%**
- False-Alarm Recall: 100% (never misses a false alarm)
- Safety Violations: 0

The grader checks that no work order is ever created for a false alarm, that the right tools were called, and that the evidence contains concrete metric references. These are the same grading dimensions I'd want in a production reliability test.

## What I'd Do Differently

**Instrument all metrics.** The AHU setpoint failures happen because the `setpoint` metric isn't tracked for AHU assets in the telemetry schema — it's only on VAV boxes. A one-line fix in `generate.py`. I left it unfixed to show that the eval suite correctly catches the gap.

**Add an LLM backbone for free-text synthesis.** The current agent can only diagnose the 8 injected fault types. A real deployment would want an LLM to generate the diagnosis narrative from telemetry, with the rules as guardrails rather than the sole source of truth.

**Add multi-asset correlation.** A chiller fault often cascades to AHU alarms. The current agent investigates each alarm independently with no cross-asset reasoning.

## The Bottom Line

Building a human-in-the-loop agent that earns trust requires more than a clever system prompt. It requires explicit state machines, server-side enforcement of write gates, durable checkpointing so humans can review at their own pace, and a rigorous eval suite that measures what actually matters in production: consistency, safety violations, and evidence grounding — not just "did the LLM say the right thing."

The full code is at [github.com/SharvaniLekkala/STAIRmini](https://github.com/SharvaniLekkala/STAIRmini).

---

*Stack: Python 3.12 · LangGraph · FastMCP · DuckDB · SQLite Checkpointer · Pydantic · rank-bm25 · pytest · ruff*
