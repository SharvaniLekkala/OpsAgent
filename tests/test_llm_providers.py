"""Unit tests for the unified multi-provider LLM client architecture (mocked, no network)."""

import json
import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest

from opsagent.agent import node_diagnose
from opsagent.llm import (
    GeminiClient,
    LLMConfigurationError,
    LLMProviderUnavailableError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMTimeoutError,
    MockLLMClient,
    OllamaClient,
    OpenAIClient,
    estimate_cost_usd,
    get_llm_client,
    get_provider_status,
)


def _make_response(status_code: int, body: dict | str, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "http://test.local/api")
    if isinstance(body, dict):
        return httpx.Response(status_code, json=body, headers=headers or {}, request=req)
    return httpx.Response(status_code, text=body, headers=headers or {}, request=req)


def test_factory_defaults_to_ollama_and_supports_legacy_env(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPSAGENT_LLM_PROVIDER", raising=False)
    client = get_llm_client()
    assert isinstance(client, OllamaClient)
    assert client.provider == "ollama"

    monkeypatch.setenv("OPSAGENT_LLM_PROVIDER", "mock")
    assert isinstance(get_llm_client(), MockLLMClient)

    # New LLM_PROVIDER takes precedence over legacy OPSAGENT_LLM_PROVIDER
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert isinstance(get_llm_client(), OllamaClient)


def test_factory_rejects_unknown_provider():
    with pytest.raises(LLMConfigurationError):
        get_llm_client("nonexistent-provider")


def test_missing_cloud_keys_raise_configuration_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMConfigurationError):
        OpenAIClient(api_key="")
    with pytest.raises(LLMConfigurationError):
        GeminiClient(api_key="")


def test_ollama_client_parses_usage_and_zero_cost():
    fake_json = {
        "message": {"content": json.dumps({"root_cause": "clogged_filter"})},
        "prompt_eval_count": 120,
        "eval_count": 40,
    }
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = _make_response(200, fake_json)
    with patch("opsagent.llm.httpx.Client", return_value=mock_http):
        client = OllamaClient(model="qwen2.5:3b", base_url="http://localhost:11434")
        resp = client.generate_json("sys", "user")

    assert resp.provider == "ollama"
    assert resp.model == "qwen2.5:3b"
    assert resp.prompt_tokens == 120
    assert resp.completion_tokens == 40
    assert resp.total_tokens == 160
    assert resp.estimated_cost_usd == 0.0
    assert resp.latency_ms >= 0.0
    assert resp.attempts == 1


def test_openai_client_parses_response_and_cost():
    fake_json = {
        "choices": [{"message": {"content": json.dumps({"root_cause": "pump_cavitation"})}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
    }
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = _make_response(200, fake_json)
    with patch("opsagent.llm.httpx.Client", return_value=mock_http):
        client = OpenAIClient(model="gpt-4o-mini", api_key="sk-testsecretkey1234567890")
        resp = client.generate_json("sys", "user")

    assert resp.provider == "openai"
    assert resp.total_tokens == 1500
    assert resp.estimated_cost_usd == estimate_cost_usd("openai", "gpt-4o-mini", 1000, 500)
    assert resp.estimated_cost_usd is not None and resp.estimated_cost_usd > 0


def test_gemini_client_parses_response_and_redacts_key_in_logs(caplog):
    fake_key = "AIzaSyTESTKEY1234567890ABCDEFGHIJ"
    fake_json = {
        "candidates": [{"content": {"parts": [{"text": json.dumps({"root_cause": "sensor_drift"})}]}}],
        "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 50, "totalTokenCount": 250},
    }
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = _make_response(200, fake_json)
    with (
        caplog.at_level(logging.INFO, logger="opsagent.llm"),
        patch("opsagent.llm.httpx.Client", return_value=mock_http),
    ):
        client = GeminiClient(model="gemini-2.0-flash", api_key=fake_key)
        resp = client.generate_json("sys", "SENSITIVE_PROMPT_SHOULD_NOT_BE_LOGGED")

    assert resp.provider == "gemini"
    assert resp.total_tokens == 250
    assert resp.estimated_cost_usd is not None
    log_text = " ".join(r.message for r in caplog.records)
    assert fake_key not in log_text
    assert "SENSITIVE_PROMPT_SHOULD_NOT_BE_LOGGED" not in log_text


def test_retry_with_backoff_recovers_from_429():
    rate_resp = _make_response(429, {"error": {"message": "Rate limit"}}, headers={"Retry-After": "0.05"})
    ok_resp = _make_response(
        200,
        {"message": {"content": "{}"}, "prompt_eval_count": 10, "eval_count": 5},
    )
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.side_effect = [rate_resp, ok_resp]
    with patch("opsagent.llm.httpx.Client", return_value=mock_http), patch("opsagent.llm.time.sleep"):
        client = OllamaClient(model="qwen2.5:3b", max_retries=2)
        resp = client.generate_json("sys", "user")
    assert resp.attempts == 2


def test_rate_limit_exhaustion_raises():
    rate_resp = _make_response(429, {"error": {"message": "Too many requests"}})
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = rate_resp
    with patch("opsagent.llm.httpx.Client", return_value=mock_http), patch("opsagent.llm.time.sleep"):
        client = OllamaClient(model="qwen2.5:3b", max_retries=1)
        with pytest.raises(LLMRateLimitError):
            client.generate_json("sys", "user")


def test_quota_exhaustion_fails_fast_without_retry():
    quota_resp = _make_response(429, json.dumps({"error": {"code": "insufficient_quota", "message": "quota exceeded"}}))
    mock_http = MagicMock()
    post_fn = mock_http.__enter__.return_value.post
    post_fn.return_value = quota_resp
    with patch("opsagent.llm.httpx.Client", return_value=mock_http):
        client = OpenAIClient(model="gpt-4o-mini", api_key="sk-testsecretkey1234567890", max_retries=3)
        with pytest.raises(LLMQuotaExhaustedError):
            client.generate_json("sys", "user")
    assert post_fn.call_count == 1


def test_timeout_and_unavailable_handling():
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.side_effect = httpx.ReadTimeout("timed out")
    with patch("opsagent.llm.httpx.Client", return_value=mock_http), patch("opsagent.llm.time.sleep"):
        client = OllamaClient(model="qwen2.5:3b", max_retries=1, timeout=1.0)
        with pytest.raises(LLMTimeoutError):
            client.generate_json("sys", "user")

    mock_http2 = MagicMock()
    mock_http2.__enter__.return_value.post.side_effect = httpx.ConnectError("connection refused")
    with patch("opsagent.llm.httpx.Client", return_value=mock_http2), patch("opsagent.llm.time.sleep"):
        client = OllamaClient(model="qwen2.5:3b", max_retries=1, timeout=1.0)
        with pytest.raises(LLMProviderUnavailableError):
            client.generate_json("sys", "user")


def test_node_diagnose_falls_back_gracefully_on_provider_failure():
    class DownLLM(OllamaClient):
        def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1):
            raise LLMProviderUnavailableError("Ollama offline", provider="ollama", model="qwen2.5:3b")

    state = {
        "alarm_id": "ALM-013",
        "asset_id": "AHU-1",
        "alarm_info": {"description": "Filter differential pressure exceeds 1.8 in.w.g."},
        "asset_info": {"asset_type": "ahu"},
        "telemetry_summary": {"filter_dp": {"count": 10, "summary": {"max": 1.9, "mean": 1.8}}},
        "runbook_sections": [],
        "diagnosis_mode": "hybrid",
        "tokens_used": 0,
    }
    out = node_diagnose(state, llm_client=DownLLM())
    assert out["diagnosis"]["source"] == "rules_fallback"
    assert out["diagnosis"]["root_cause"] == "clogged_filter"
    assert out["llm_provider"] == "ollama"


def test_provider_status_never_exposes_api_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value-123456")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSuperSecretGeminiKey1234567890")
    status = get_provider_status("mock")
    raw = json.dumps(status)
    assert "sk-super-secret-value-123456" not in raw
    assert "AIzaSuperSecretGeminiKey1234567890" not in raw
    names = [p["provider"] for p in status["providers"]]
    assert set(names) == {"ollama", "openai", "gemini", "mock"}


def test_cost_estimation_returns_none_for_unknown_model():
    assert estimate_cost_usd("openai", "some-custom-model", 1000, 500) is None
    assert estimate_cost_usd("openai", "gpt-4o-mini", 0, 0) is None
