"""PII detection and configurable masking for OpsAgent 2.0.

Uses Microsoft Presidio (`presidio_analyzer` + `presidio_anonymizer`) natively
when installed. When Presidio or spaCy models are absent in lightweight local/CI
environments, falls back cleanly to conservative deterministic regex detectors
that preserve HVAC operational identifiers (e.g., AHU-1, CH-1, MERV-13, ALM-001).

Never logs raw PII values — only entity types and counts.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("opsagent.privacy")

_PRESIDIO_ANALYZER: Any = None
_PRESIDIO_ANONYMIZER: Any = None
_PRESIDIO_CHECKED = False

SUPPORTED_POLICIES = ("mask", "redact", "audit_only", "disabled")

_OPERATIONAL_ID_RE = re.compile(
    r"^(?:AHU|CH|VAV|PUMP|ALM|INJ|WO|LOG|QA)-\d+(?:-[A-Z0-9]+)?$|^MERV-\d+$",
    re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    """Validate candidate credit card numbers using the Luhn checksum."""
    nums = [int(ch) for ch in digits if ch.isdigit()]
    if len(nums) < 13 or len(nums) > 19:
        return False
    checksum = 0
    parity = len(nums) % 2
    for idx, digit in enumerate(nums):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _try_load_presidio() -> tuple[Any, Any]:
    global _PRESIDIO_ANALYZER, _PRESIDIO_ANONYMIZER, _PRESIDIO_CHECKED
    if _PRESIDIO_CHECKED:
        return _PRESIDIO_ANALYZER, _PRESIDIO_ANONYMIZER
    _PRESIDIO_CHECKED = True
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        _PRESIDIO_ANALYZER = AnalyzerEngine()
        _PRESIDIO_ANONYMIZER = AnonymizerEngine()
        logger.info("Presidio PII engine initialized.")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.info("Presidio unavailable (%s); using deterministic regex PII fallback.", type(exc).__name__)
        _PRESIDIO_ANALYZER = None
        _PRESIDIO_ANONYMIZER = None
    return _PRESIDIO_ANALYZER, _PRESIDIO_ANONYMIZER


def get_pii_policy() -> str:
    """Return configured PII policy from env (mask | redact | audit_only | disabled)."""
    val = os.environ.get("PII_POLICY", "mask").lower().strip()
    return val if val in SUPPORTED_POLICIES else "mask"


@dataclass
class PIIScanResult:
    """Result of scanning/masking a string for PII without exposing matched values."""

    text: str
    redacted_count: int = 0
    entity_counts: dict[str, int] = field(default_factory=dict)
    backend: str = "regex_fallback"
    policy: str = "mask"

    @property
    def has_pii(self) -> bool:
        return sum(self.entity_counts.values()) > 0


# Conservative deterministic regex patterns (ordered most-specific first)
_REGEX_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9\-_]{16,}|AIza[A-Za-z0-9\-_]{20,})\b")),
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{1,4}\b")),
    ("PHONE_NUMBER", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    (
        "PERSON",
        re.compile(
            r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Contact:|Caller:|Technician:|Operator:)\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"
        ),
    ),
]


def _apply_replacement(entity_type: str, policy: str) -> str:
    if policy == "redact":
        return "[REDACTED]"
    return f"<{entity_type}>"


def _regex_scan_and_mask(text: str, policy: str) -> PIIScanResult:
    entity_counts: dict[str, int] = {}
    working = text

    for entity_type, pattern in _REGEX_RULES:
        def _repl(match: re.Match[str], et: str = entity_type) -> str:
            raw = match.group(0)
            if et == "PERSON":
                name_part = match.group(1)
                if _OPERATIONAL_ID_RE.match(name_part):
                    return raw
                entity_counts[et] = entity_counts.get(et, 0) + 1
                if policy == "audit_only":
                    return raw
                prefix = raw[: raw.rfind(name_part)]
                return f"{prefix}{_apply_replacement(et, policy)}"

            if et == "CREDIT_CARD" and not _luhn_valid(raw):
                return raw

            if et == "IP_ADDRESS":
                octets = raw.split(".")
                if any(int(o) > 255 for o in octets):
                    return raw

            if _OPERATIONAL_ID_RE.match(raw):
                return raw

            entity_counts[et] = entity_counts.get(et, 0) + 1
            if policy == "audit_only":
                return raw
            return _apply_replacement(et, policy)

        working = pattern.sub(_repl, working)

    redacted = 0 if policy == "audit_only" else sum(entity_counts.values())
    return PIIScanResult(
        text=working,
        redacted_count=redacted,
        entity_counts=entity_counts,
        backend="regex_fallback",
        policy=policy,
    )


def scan_and_mask_pii(
    text: str,
    policy: str | None = None,
    prefer_presidio: bool = True,
) -> PIIScanResult:
    """Detect and optionally mask PII in text.

    Always preserves HVAC asset identifiers (AHU-1, CH-1, VAV-101, PUMP-1, MERV-13).
    """
    if not text:
        return PIIScanResult(text=text, policy=policy or get_pii_policy())

    active_policy = (policy or get_pii_policy()).lower().strip()
    if active_policy == "disabled":
        return PIIScanResult(text=text, policy="disabled", backend="disabled")

    analyzer, anonymizer = _try_load_presidio() if prefer_presidio else (None, None)
    if analyzer is not None and anonymizer is not None:
        try:
            entities = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "PERSON", "IP_ADDRESS"]
            results = analyzer.analyze(text=text, entities=entities, language="en")
            # Filter out operational equipment identifiers
            filtered = [
                r for r in results if not _OPERATIONAL_ID_RE.match(text[r.start : r.end].strip())
            ]
            entity_counts: dict[str, int] = {}
            for r in filtered:
                entity_counts[r.entity_type] = entity_counts.get(r.entity_type, 0) + 1

            masked_text = text
            if active_policy != "audit_only" and filtered:
                from presidio_anonymizer.entities import OperatorConfig

                ops = {
                    r.entity_type: OperatorConfig("replace", {"new_value": _apply_replacement(r.entity_type, active_policy)})
                    for r in filtered
                }
                masked_text = anonymizer.anonymize(
                    text=text,
                    analyzer_results=filtered,
                    operators=ops,
                ).text

            # Also apply API key pattern which Presidio default recognizers skip
            key_res = _regex_scan_and_mask(masked_text, active_policy)
            for k, v in key_res.entity_counts.items():
                if k == "API_KEY":
                    entity_counts[k] = entity_counts.get(k, 0) + v
            final_text = key_res.text if "API_KEY" in key_res.entity_counts else masked_text

            if entity_counts:
                logger.info("PII detected (backend=presidio, policy=%s, counts=%s)", active_policy, entity_counts)
            return PIIScanResult(
                text=final_text,
                redacted_count=0 if active_policy == "audit_only" else sum(entity_counts.values()),
                entity_counts=entity_counts,
                backend="presidio",
                policy=active_policy,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Presidio scan failed (%s); falling back to regex.", type(exc).__name__)

    res = _regex_scan_and_mask(text, active_policy)
    if res.has_pii:
        logger.info("PII detected (backend=regex_fallback, policy=%s, counts=%s)", active_policy, res.entity_counts)
    return res


def sanitize_for_log(value: Any) -> Any:
    """Recursively mask PII and secrets in structured values before logging or auditing."""
    if isinstance(value, str):
        return scan_and_mask_pii(value, policy="mask").text
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in ("api_key", "approval_token", "authorization", "secret", "password") else sanitize_for_log(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sanitize_for_log(item) for item in value]
    return value


def get_privacy_backend_status() -> dict[str, Any]:
    """Return non-sensitive metadata about active PII detection backend."""
    analyzer, _ = _try_load_presidio()
    return {
        "policy": get_pii_policy(),
        "presidio_available": analyzer is not None,
        "active_backend": "presidio" if analyzer is not None else "regex_fallback",
        "supported_entities": [
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "CREDIT_CARD",
            "US_SSN",
            "IP_ADDRESS",
            "API_KEY",
            "PERSON",
        ],
    }
