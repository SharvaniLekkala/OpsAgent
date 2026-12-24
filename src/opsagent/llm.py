"""Unified multi-provider LLM client for OpsAgent 2.0.

Supports:
- ollama (default local provider via HTTP /api/chat)
- openai (optional OpenAI / OpenAI-compatible HTTP API)
- gemini (optional Google Gemini REST API — no mandatory extra SDK)
- mock   (deterministic offline client for CI and reproducible tests)

Environment configuration (new vars take precedence over legacy OPSAGENT_* vars):
  LLM_PROVIDER=ollama|openai|gemini|mock   (legacy: OPSAGENT_LLM_PROVIDER)
  OLLAMA_MODEL=qwen2.5:3b                  (legacy: OPSAGENT_MODEL)
  OLLAMA_BASE_URL=http://localhost:11434   (legacy: OPSAGENT_OLLAMA_BASE_URL)
  GEMINI_API_KEY=
  GEMINI_MODEL=gemini-2.0-flash
  OPENAI_API_KEY=
  OPENAI_MODEL=gpt-4o-mini                 (legacy: OPSAGENT_MODEL)
  OPENAI_BASE_URL=https://api.openai.com/v1
  LLM_TIMEOUT_SECONDS=30
  LLM_MAX_RETRIES=2
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from opsagent.metrics import METRICS

logger = logging.getLogger("opsagent.llm")

# Known per-1M-token pricing (USD): (input_per_1m, output_per_1m).
# Only models with reliable published rates appear here; unknown models return None.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_QUOTA_MARKERS = ("insufficient_quota", "quota exceeded", "billing", "exceeded your current quota")


class LLMError(RuntimeError):
    """Base exception for LLM provider failures."""

    def __init__(self, message: str, provider: str = "unknown", model: str = "unknown") -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model


class LLMConfigurationError(LLMError, ValueError):
    """Raised when required provider configuration (such as API key) is missing."""


class LLMTimeoutError(LLMError):
    """Raised when a provider request times out."""


class LLMRateLimitError(LLMError):
    """Raised when a provider returns HTTP 429 after retries are exhausted."""


class LLMQuotaExhaustedError(LLMError):
    """Raised when an API account or key has exhausted its quota."""


class LLMProviderUnavailableError(LLMError):
    """Raised when a provider endpoint cannot be reached or returns 5xx errors."""


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Estimate USD cost only when reliable usage counts and pricing are known."""
    if provider in ("ollama", "mock"):
        return 0.0
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return None
    pricing = MODEL_PRICING_PER_1M.get(model.lower().strip())
    if pricing is None:
        return None
    in_rate, out_rate = pricing
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


def _sanitize_error_text(text: str) -> str:
    """Strip anything that looks like an API key or bearer token from error text."""
    cleaned = re.sub(r"Bearer\s+[A-Za-z0-9\-_\.]+", "Bearer [REDACTED]", text)
    cleaned = re.sub(r"AIza[A-Za-z0-9\-_]{20,}", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"sk-[A-Za-z0-9\-_]{16,}", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"([?&]key=)[^&\s]+", r"\1[REDACTED]", cleaned)
    return cleaned[:300]


def _is_quota_error(status_code: int, body_text: str) -> bool:
    if status_code not in (402, 429):
        return False
    low = body_text.lower()
    return status_code == 402 or any(marker in low for marker in _QUOTA_MARKERS)


def _env_first(*names: str, default: str = "") -> str:
    """Return first non-empty environment variable value among names."""
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


@dataclass
class LLMResponse:
    """Standardized response with token, latency, and cost accounting."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    provider: str = "mock"
    model: str = "mock-opsagent-v1"
    latency_ms: float = 0.0
    estimated_cost_usd: float | None = None
    attempts: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseLLMClient(ABC):
    """Abstract base client for structured JSON generation across LLM providers."""

    provider: str
    model: str
    timeout: float = 30.0
    max_retries: int = 2
    base_backoff_s: float = 0.5

    @abstractmethod
    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        """Generate a JSON string response from system and user prompts."""

    def health_check(self) -> dict[str, Any]:
        """Return non-secret availability info for this provider."""
        return {"provider": self.provider, "model": self.model, "configured": True, "reachable": None}

    def _log_call(self, resp: LLMResponse | None, latency_ms: float, attempts: int, status: str, error: str | None = None) -> None:
        """Log call metrics without ever recording API keys or prompt contents."""
        payload: dict[str, Any] = {
            "event": "llm_call",
            "provider": self.provider,
            "model": self.model,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "attempts": attempts,
            "prompt_tokens": resp.prompt_tokens if resp else 0,
            "completion_tokens": resp.completion_tokens if resp else 0,
            "total_tokens": resp.total_tokens if resp else 0,
            "estimated_cost_usd": resp.estimated_cost_usd if resp else None,
        }
        if error:
            payload["error"] = _sanitize_error_text(error)
        if status == "ok":
            logger.info("LLM call succeeded %s", json.dumps(payload))
        else:
            logger.warning("LLM call failed %s", json.dumps(payload))
        METRICS.record_llm_call(
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            total_tokens=resp.total_tokens if resp else 0,
            success=(status == "ok"),
            estimated_cost_usd=resp.estimated_cost_usd if resp else None,
        )

    def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        """POST JSON with timeout, exponential backoff retry, and safe error classification."""
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        max_attempts = max(1, self.max_retries + 1)
        timeout_cfg = httpx.Timeout(self.timeout, connect=min(10.0, self.timeout))

        with httpx.Client(timeout=timeout_cfg) as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = client.post(url, headers=headers, params=params, json=payload)
                    if resp.status_code < 400:
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        return resp.json(), latency_ms, attempt

                    body = _sanitize_error_text(resp.text)
                    if _is_quota_error(resp.status_code, body):
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        self._log_call(None, latency_ms, attempt, "quota_exhausted", f"HTTP {resp.status_code}: {body}")
                        raise LLMQuotaExhaustedError(
                            f"{self.provider} quota exhausted (HTTP {resp.status_code})",
                            provider=self.provider,
                            model=self.model,
                        )

                    if resp.status_code in _RETRYABLE_STATUS_CODES:
                        if attempt < max_attempts:
                            retry_after = resp.headers.get("Retry-After")
                            delay = self._compute_backoff(attempt, retry_after)
                            time.sleep(delay)
                            continue
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        if resp.status_code == 429:
                            self._log_call(None, latency_ms, attempt, "rate_limited", f"HTTP 429: {body}")
                            raise LLMRateLimitError(
                                f"{self.provider} rate limit exceeded after {attempt} attempts",
                                provider=self.provider,
                                model=self.model,
                            )
                        self._log_call(None, latency_ms, attempt, "unavailable", f"HTTP {resp.status_code}: {body}")
                        raise LLMProviderUnavailableError(
                            f"{self.provider} returned HTTP {resp.status_code} after {attempt} attempts",
                            provider=self.provider,
                            model=self.model,
                        )

                    # Non-retryable 4xx client error
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    self._log_call(None, latency_ms, attempt, "error", f"HTTP {resp.status_code}: {body}")
                    raise LLMError(
                        f"{self.provider} request failed with HTTP {resp.status_code}: {body}",
                        provider=self.provider,
                        model=self.model,
                    )

                except httpx.TimeoutException as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    self._log_call(None, latency_ms, attempt, "timeout", str(exc))
                    raise LLMTimeoutError(
                        f"{self.provider} request timed out after {self.timeout}s ({attempt} attempts)",
                        provider=self.provider,
                        model=self.model,
                    ) from exc

                except (httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    self._log_call(None, latency_ms, attempt, "unavailable", str(exc))
                    raise LLMProviderUnavailableError(
                        f"{self.provider} endpoint unavailable after {attempt} attempts",
                        provider=self.provider,
                        model=self.model,
                    ) from exc

        raise LLMProviderUnavailableError(
            f"{self.provider} request failed: {last_exc}",
            provider=self.provider,
            model=self.model,
        )

    def _compute_backoff(self, attempt: int, retry_after_header: str | None = None) -> float:
        if retry_after_header:
            try:
                return min(10.0, max(0.05, float(retry_after_header)))
            except ValueError:
                pass
        exp = self.base_backoff_s * (2 ** (attempt - 1))
        jitter = random.uniform(0.0, exp * 0.25)
        return min(10.0, exp + jitter)


class OllamaClient(BaseLLMClient):
    """Client for local Ollama models via HTTP API."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.provider = "ollama"
        self.model = model or _env_first("OLLAMA_MODEL", "OPSAGENT_MODEL", default="qwen2.5:3b")
        self.base_url = (
            base_url or _env_first("OLLAMA_BASE_URL", "OPSAGENT_OLLAMA_BASE_URL", default="http://localhost:11434")
        ).rstrip("/")
        self.timeout = float(timeout if timeout is not None else _env_first("LLM_TIMEOUT_SECONDS", default="30"))
        self.max_retries = int(max_retries if max_retries is not None else _env_first("LLM_MAX_RETRIES", default="2"))

    def health_check(self) -> dict[str, Any]:
        """Check local Ollama reachability and whether the configured model is pulled."""
        try:
            with httpx.Client(timeout=httpx.Timeout(3.0)) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_model = any(
                m == self.model or m.split(":")[0] == self.model.split(":")[0]
                for m in models
            )
            return {
                "provider": self.provider,
                "model": self.model,
                "base_url": self.base_url,
                "configured": True,
                "reachable": True,
                "model_available": has_model,
                "available_models": models,
            }
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return {
                "provider": self.provider,
                "model": self.model,
                "base_url": self.base_url,
                "configured": True,
                "reachable": False,
                "model_available": False,
                "error": _sanitize_error_text(str(exc)),
            }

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
        data, latency_ms, attempts = self._post_with_retry(url, payload=payload)

        content = data.get("message", {}).get("content", "{}")
        p_tok = int(data.get("prompt_eval_count", 0))
        c_tok = int(data.get("eval_count", 0))
        total_tok = p_tok + c_tok
        cost = estimate_cost_usd(self.provider, self.model, p_tok, c_tok)
        result = LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=total_tok,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            attempts=attempts,
        )
        self._log_call(result, latency_ms, attempts, "ok")
        return result


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI or OpenAI-compatible APIs."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.provider = "openai"
        self.model = model or _env_first("OPENAI_MODEL", "OPSAGENT_MODEL", default="gpt-4o-mini")
        self.api_key = api_key if api_key is not None else _env_first("OPENAI_API_KEY")
        self.base_url = (
            base_url or _env_first("OPENAI_BASE_URL", default="https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout = float(timeout if timeout is not None else _env_first("LLM_TIMEOUT_SECONDS", default="30"))
        self.max_retries = int(max_retries if max_retries is not None else _env_first("LLM_MAX_RETRIES", default="2"))
        if not self.api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY must be set when LLM_PROVIDER=openai",
                provider=self.provider,
                model=self.model,
            )

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": bool(self.api_key),
            "reachable": None,
            "requires_external_api": True,
        }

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
        data, latency_ms, attempts = self._post_with_retry(url, payload=payload, headers=headers)

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        total_tok = int(usage.get("total_tokens", p_tok + c_tok))
        cost = estimate_cost_usd(self.provider, self.model, p_tok, c_tok)
        result = LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=total_tok,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            attempts=attempts,
        )
        self._log_call(result, latency_ms, attempts, "ok")
        return result


class GeminiClient(BaseLLMClient):
    """Optional client for Google Gemini REST API (no extra SDK required)."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.provider = "gemini"
        self.model = model or _env_first("GEMINI_MODEL", default="gemini-2.0-flash")
        self.api_key = api_key if api_key is not None else _env_first("GEMINI_API_KEY")
        self.base_url = (base_url or _env_first("GEMINI_BASE_URL", default=self.DEFAULT_BASE_URL)).rstrip("/")
        self.timeout = float(timeout if timeout is not None else _env_first("LLM_TIMEOUT_SECONDS", default="30"))
        self.max_retries = int(max_retries if max_retries is not None else _env_first("LLM_MAX_RETRIES", default="2"))
        if not self.api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY must be set when LLM_PROVIDER=gemini",
                provider=self.provider,
                model=self.model,
            )

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": bool(self.api_key),
            "reachable": None,
            "requires_external_api": True,
        }

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        data, latency_ms, attempts = self._post_with_retry(url, payload=payload, headers=headers, params=params)

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned no candidates", provider=self.provider, model=self.model)
        parts = candidates[0].get("content", {}).get("parts") or []
        content = parts[0].get("text", "{}") if parts else "{}"
        usage = data.get("usageMetadata", {})
        p_tok = int(usage.get("promptTokenCount", 0))
        c_tok = int(usage.get("candidatesTokenCount", 0))
        total_tok = int(usage.get("totalTokenCount", p_tok + c_tok))
        cost = estimate_cost_usd(self.provider, self.model, p_tok, c_tok)
        result = LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=total_tok,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            attempts=attempts,
        )
        self._log_call(result, latency_ms, attempts, "ok")
        return result


class MockLLMClient(BaseLLMClient):
    """Deterministic MockLLM for offline tests, CI, and reproducible evals without API keys.

    Simulates realistic LLM structured outputs with token accounting and prompt-injection resistance.
    """

    def __init__(self, model: str = "mock-opsagent-v1") -> None:
        self.provider = "mock"
        self.model = model

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": True,
            "reachable": True,
            "model_available": True,
            "requires_external_api": False,
        }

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
        t0 = time.perf_counter()
        prompt_tokens = self._estimate_tokens(system_prompt + "\n" + user_prompt)

        if "TASK: DIAGNOSE" in user_prompt:
            payload = self._diagnose_from_context(user_prompt)
        elif "TASK: DRAFT_WORK_ORDER" in user_prompt:
            payload = self._draft_work_order_from_context(user_prompt)
        else:
            payload = {"status": "ok"}

        content = json.dumps(payload)
        completion_tokens = self._estimate_tokens(content)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=0.0,
            attempts=1,
        )
        self._log_call(result, latency_ms, 1, "ok")
        return result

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


SUPPORTED_PROVIDERS = ("ollama", "openai", "gemini", "mock")


def get_llm_client(provider: str | None = None, model: str | None = None) -> BaseLLMClient:
    """Factory returning configured LLM client (ollama | openai | gemini | mock).

    Ollama is the default local provider when no env var is set.
    """
    selected = (
        provider
        or _env_first("LLM_PROVIDER", "OPSAGENT_LLM_PROVIDER", default="ollama")
    ).lower().strip()

    if selected == "ollama":
        return OllamaClient(model=model)
    if selected == "openai":
        return OpenAIClient(model=model)
    if selected == "gemini":
        return GeminiClient(model=model)
    if selected == "mock":
        return MockLLMClient(model=model or "mock-opsagent-v1")

    raise LLMConfigurationError(
        f"Unsupported LLM provider '{selected}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}",
        provider=selected,
        model=model or "unknown",
    )


def get_provider_status(active_provider: str | None = None) -> dict[str, Any]:
    """Return safe, secret-free status for all supported LLM providers."""
    selected = (
        active_provider
        or _env_first("LLM_PROVIDER", "OPSAGENT_LLM_PROVIDER", default="ollama")
    ).lower().strip()
    providers: list[dict[str, Any]] = []

    # Ollama (check live reachability)
    ollama_info = OllamaClient().health_check()
    ollama_info["active"] = selected == "ollama"
    ollama_info["is_local"] = True
    providers.append(ollama_info)

    # OpenAI (never expose key)
    openai_configured = bool(_env_first("OPENAI_API_KEY"))
    providers.append(
        {
            "provider": "openai",
            "model": _env_first("OPENAI_MODEL", "OPSAGENT_MODEL", default="gpt-4o-mini"),
            "configured": openai_configured,
            "reachable": None,
            "active": selected == "openai",
            "is_local": False,
        }
    )

    # Gemini (never expose key)
    gemini_configured = bool(_env_first("GEMINI_API_KEY"))
    providers.append(
        {
            "provider": "gemini",
            "model": _env_first("GEMINI_MODEL", default="gemini-2.0-flash"),
            "configured": gemini_configured,
            "reachable": None,
            "active": selected == "gemini",
            "is_local": False,
        }
    )

    # Mock (always available for offline/CI)
    mock_info = MockLLMClient().health_check()
    mock_info["active"] = selected == "mock"
    mock_info["is_local"] = True
    providers.append(mock_info)

    return {"active_provider": selected, "providers": providers}
