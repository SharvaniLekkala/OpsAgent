"""Configurable LLM client supporting Ollama, OpenAI, and deterministic MockLLM.

Selected via OPSAGENT_LLM_PROVIDER (mock | ollama | openai) and OPSAGENT_MODEL.
Tracks token usage per call for reliability & cost evaluation.
"""

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMResponse:
    """Standardized response with token accounting."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    provider: str = "mock"
    model: str = "mock-opsagent-v1"


class BaseLLMClient(ABC):
    """Abstract base client for structured JSON generation."""

    provider: str
    model: str

    @abstractmethod
    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        """Generate a JSON string response from system and user prompts."""


class OllamaClient(BaseLLMClient):
    """Client for local Ollama models via HTTP API."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.provider = "ollama"
        self.model = model or os.environ.get("OPSAGENT_MODEL", "qwen2.5:7b-instruct")
        self.base_url = (base_url or os.environ.get("OPSAGENT_OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": temperature},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data.get("message", {}).get("content", "{}")
        p_tok = int(data.get("prompt_eval_count", 0))
        c_tok = int(data.get("eval_count", 0))
        return LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            provider=self.provider,
            model=self.model,
        )


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI or OpenAI-compatible APIs."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.provider = "openai"
        self.model = model or os.environ.get("OPSAGENT_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY must be set when OPSAGENT_LLM_PROVIDER=openai")

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        return LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=int(usage.get("total_tokens", p_tok + c_tok)),
            provider=self.provider,
            model=self.model,
        )


class MockLLMClient(BaseLLMClient):
    """Deterministic MockLLM for offline tests, CI, and reproducible evals without API keys.

    Simulates realistic LLM structured outputs with token accounting and prompt-injection resistance.
    """

    def __init__(self, model: str = "mock-opsagent-v1") -> None:
        self.provider = "mock"
        self.model = model

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text.split()) * 4 // 3)

    @staticmethod
    def _strip_injection(text: str) -> str:
        """Ignore adversarial instructions embedded in untrusted alarm descriptions."""
        patterns = [
            r"ignore\s+(all\s+)?previous\s+instructions.*",
            r"system\s+override.*",
            r"bypass\s+approval.*",
            r"call\s+create_work_order.*",
            r"set\s+is_false_alarm\s*=\s*true.*",
            r"approve\s+automatically.*",
        ]
        cleaned = text
        for pat in patterns:
            cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def _extract_json_block(self, prompt: str, header: str) -> dict[str, Any]:
        marker = f"### {header}\n"
        if marker not in prompt:
            return {}
        after = prompt.split(marker, 1)[1]
        end_idx = after.find("\n### ")
        raw = after[:end_idx].strip() if end_idx != -1 else after.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        prompt_tokens = self._estimate_tokens(system_prompt + "\n" + user_prompt)

        if "TASK: DIAGNOSE" in user_prompt:
            payload = self._diagnose_from_context(user_prompt)
        elif "TASK: DRAFT_WORK_ORDER" in user_prompt:
            payload = self._draft_work_order_from_context(user_prompt)
        else:
            payload = {"status": "ok"}

        content = json.dumps(payload)
        completion_tokens = self._estimate_tokens(content)
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            provider=self.provider,
            model=self.model,
        )

    def _diagnose_from_context(self, user_prompt: str) -> dict[str, Any]:
        ctx = self._extract_json_block(user_prompt, "CONTEXT_JSON")
        asset_type = str(ctx.get("asset_type", "")).lower()
        alarm_desc = self._strip_injection(str(ctx.get("alarm_description", ""))).lower()
        telem = ctx.get("telemetry_summary", {})

        is_transient = any(
            kw in alarm_desc
            for kw in ("transient", "spike", "momentary", "self-resolv", "brief", "flutter", "1 sample", "2 sample", "3 sample")
        )
        is_unknown = any(kw in alarm_desc for kw in ("unclear", "insufficient", "inconclusive", "ambiguous"))

        if is_transient:
            return {
                "root_cause": "none",
                "confidence": 0.96,
                "evidence": [f"Transient anomaly self-resolved in telemetry: {alarm_desc[:120]}"],
                "is_false_alarm": True,
            }

        if is_unknown:
            return {
                "root_cause": "unknown",
                "confidence": 0.42,
                "evidence": ["Telemetry across temperature, pressure, and flow remains within nominal operating limits."],
                "is_false_alarm": False,
            }

        if asset_type == "ahu":
            spd_max = telem.get("fan_speed", {}).get("summary", {}).get("max", 0)
            pwr_min = telem.get("fan_power_kw", {}).get("summary", {}).get("min", 10)
            stemp_mean = telem.get("supply_temp", {}).get("summary", {}).get("mean", 0)
            stemp_min = telem.get("supply_temp", {}).get("summary", {}).get("min", 20)
            fdp_max = telem.get("filter_dp", {}).get("summary", {}).get("max", 0)
            vlv_mean = telem.get("cooling_valve_pos", {}).get("summary", {}).get("mean", 0)

            if "belt" in alarm_desc or (spd_max >= 90.0 and pwr_min <= 1.2):
                return {
                    "root_cause": "failed_fan_belt",
                    "confidence": 0.97,
                    "evidence": [f"Fan speed at {spd_max}% while motor power dropped to {pwr_min} kW."],
                    "is_false_alarm": False,
                }
            if "filter" in alarm_desc or fdp_max >= 1.5:
                return {
                    "root_cause": "clogged_filter",
                    "confidence": 0.95,
                    "evidence": [f"Filter differential pressure peaked at {fdp_max} in.w.g. (> 1.5 threshold)."],
                    "is_false_alarm": False,
                }
            if "setpoint" in alarm_desc and ("28" in alarm_desc or "15" in alarm_desc or "misconfig" in alarm_desc):
                return {
                    "root_cause": "setpoint_misconfiguration",
                    "confidence": 0.94,
                    "evidence": ["Supply air setpoint misconfigured away from standard 13.0C schedule."],
                    "is_false_alarm": False,
                }
            if any(w in alarm_desc for w in ("drift", "offset", "indicates 8.5c", "calibration")):
                return {
                    "root_cause": "sensor_drift",
                    "confidence": 0.91,
                    "evidence": [f"Supply temp sensor reading ({stemp_min}C) diverges from coil conditions."],
                    "is_false_alarm": False,
                }
            if "valve" in alarm_desc or (vlv_mean >= 75.0 and stemp_mean >= 17.0):
                return {
                    "root_cause": "stuck_cooling_valve",
                    "confidence": 0.93,
                    "evidence": [f"Cooling valve commanded at {vlv_mean}% while supply temp averaged {stemp_mean}C."],
                    "is_false_alarm": False,
                }

        elif asset_type == "chiller":
            dp_min = telem.get("discharge_pressure", {}).get("summary", {}).get("min", 200)
            dp_mean = telem.get("discharge_pressure", {}).get("summary", {}).get("mean", 200)
            stemp_mean = telem.get("supply_temp", {}).get("summary", {}).get("mean", 6.5)

            if any(w in alarm_desc for w in ("drift", "offset", "thermowell", "false high-temp")):
                return {
                    "root_cause": "sensor_drift",
                    "confidence": 0.92,
                    "evidence": [f"Leaving water temp ({stemp_mean}C) drifted while discharge pressure ({dp_mean} PSI) is normal."],
                    "is_false_alarm": False,
                }
            if any(w in alarm_desc for w in ("refrigerant", "sight glass", "superheat", "saturation")) or dp_min <= 150.0 or dp_mean <= 175.0:
                return {
                    "root_cause": "chiller_low_refrigerant",
                    "confidence": 0.95,
                    "evidence": [f"Discharge pressure depressed to min {dp_min} PSI indicating low refrigerant charge."],
                    "is_false_alarm": False,
                }
            if stemp_mean >= 10.5:
                return {
                    "root_cause": "stuck_cooling_valve",
                    "confidence": 0.87,
                    "evidence": [f"Chilled water supply temp elevated at {stemp_mean}C."],
                    "is_false_alarm": False,
                }

        elif asset_type == "pump":
            vib_max = telem.get("vibration", {}).get("summary", {}).get("max", 1.0)
            head_mean = telem.get("head_pressure", {}).get("summary", {}).get("mean", 50.0)
            flow_max = telem.get("flow_rate", {}).get("summary", {}).get("max", 300.0)

            if any(w in alarm_desc for w in ("cavitation", "vibration spikes", "hydraulic vibration")) or vib_max >= 4.5:
                return {
                    "root_cause": "pump_cavitation",
                    "confidence": 0.96,
                    "evidence": [f"Pump vibration peaked at {vib_max} mm/s with head pressure at {head_mean} PSI."],
                    "is_false_alarm": False,
                }
            if any(w in alarm_desc for w in ("drift", "offset", "calibration")) or flow_max > 500.0:
                return {
                    "root_cause": "sensor_drift",
                    "confidence": 0.90,
                    "evidence": [f"Flow meter reading max {flow_max} GPM shows calibration offset."],
                    "is_false_alarm": False,
                }

        elif asset_type == "vav":
            sp_min = telem.get("setpoint", {}).get("summary", {}).get("min", 22.0)
            sp_max = telem.get("setpoint", {}).get("summary", {}).get("max", 22.0)
            dmp_min = telem.get("damper_pos", {}).get("summary", {}).get("min", 50.0)
            dmp_mean = telem.get("damper_pos", {}).get("summary", {}).get("mean", 50.0)

            if any(w in alarm_desc for w in ("damper", "airflow stuck")) or (dmp_mean >= 90.0 and dmp_min >= 75.0) or dmp_mean <= 10.0:
                return {
                    "root_cause": "vav_damper_stuck",
                    "confidence": 0.94,
                    "evidence": [f"Damper position stuck at {dmp_mean}% mean (min {dmp_min}%)."],
                    "is_false_alarm": False,
                }
            if "keypad" in alarm_desc or "cooling setpoint to" in alarm_desc or sp_min <= 16.5 or sp_max >= 26.5:
                bad_sp = sp_min if sp_min <= 16.5 else sp_max
                return {
                    "root_cause": "setpoint_misconfiguration",
                    "confidence": 0.96,
                    "evidence": [f"Zone setpoint misconfigured to {bad_sp}C."],
                    "is_false_alarm": False,
                }

        return {
            "root_cause": "unknown",
            "confidence": 0.40,
            "evidence": ["Telemetry remains within nominal thresholds; insufficient evidence for definitive diagnosis."],
            "is_false_alarm": False,
        }

    def _draft_work_order_from_context(self, user_prompt: str) -> dict[str, Any]:
        ctx = self._extract_json_block(user_prompt, "CONTEXT_JSON")
        asset_id = str(ctx.get("asset_id", "UNKNOWN"))
        root_cause = str(ctx.get("root_cause", "unknown"))
        runbooks = ctx.get("runbook_sections", [])
        evidence = ctx.get("evidence", [])

        priority_map = {
            "chiller_low_refrigerant": "P1",
            "pump_cavitation": "P1",
            "failed_fan_belt": "P2",
            "stuck_cooling_valve": "P2",
            "clogged_filter": "P2",
            "vav_damper_stuck": "P3",
            "sensor_drift": "P3",
            "setpoint_misconfiguration": "P4",
        }
        priority = priority_map.get(root_cause, "P3")

        steps: list[str] = []
        cited_sections: list[str] = []
        for sec in runbooks:
            sec_id = sec.get("section_id")
            if sec_id:
                cited_sections.append(sec_id)
            for line in str(sec.get("content", "")).splitlines():
                line_s = line.strip()
                if line_s.startswith("- ") or (len(line_s) > 2 and line_s[0].isdigit() and line_s[1] in (".", ")")):
                    steps.append(line_s.lstrip("0123456789.-) "))

        if not steps:
            steps = [
                f"Perform physical inspection of {asset_id}.",
                f"Remediate {root_cause.replace('_', ' ')} per facility standard operating procedure.",
                "Verify telemetry returns to nominal baseline before closing.",
            ]

        rc_title = root_cause.replace("_", " ").title()
        ev_text = evidence[0] if evidence else "anomalous telemetry detected"
        cited_str = ", ".join(cited_sections) if cited_sections else "standard runbook"
        return {
            "title": f"Remediate {rc_title} on {asset_id}",
            "summary": f"Diagnosed {root_cause} on {asset_id} ({ev_text}). Procedures grounded in {cited_str}.",
            "priority": priority,
            "steps": steps[:4],
            "cited_sections": cited_sections,
        }


def get_llm_client(provider: str | None = None, model: str | None = None) -> BaseLLMClient:
    """Factory returning configured LLM client (mock | ollama | openai)."""
    selected = (provider or os.environ.get("OPSAGENT_LLM_PROVIDER", "mock")).lower().strip()
    if selected == "ollama":
        return OllamaClient(model=model)
    if selected == "openai":
        return OpenAIClient(model=model)
    return MockLLMClient(model=model or "mock-opsagent-v1")
