"""RBAC, prompt-injection detection, and tool-argument validation for OpsAgent 2.0.

Enforces authorization strictly server-side using constant-time key verification.
Never relies on LLM outputs to grant permissions or approve writes.
"""

from __future__ import annotations

import hmac
import os
import re
from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    """Enterprise RBAC roles."""

    EMPLOYEE = "employee"
    MANAGER = "manager"
    ADMIN = "admin"


class Permission(str, Enum):
    """Fine-grained server-side permissions."""

    READ_DOCUMENTS = "read_documents"
    ACCESS_TOOLS = "access_tools"
    RUN_INVESTIGATION = "run_investigation"
    CREATE_WORK_ORDER = "create_work_order"
    APPROVE_WORK_ORDER = "approve_work_order"
    VIEW_MONITORING = "view_monitoring"
    MANAGE_CONFIG = "manage_config"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.EMPLOYEE: frozenset(
        {
            Permission.READ_DOCUMENTS,
            Permission.ACCESS_TOOLS,
            Permission.RUN_INVESTIGATION,
        }
    ),
    Role.MANAGER: frozenset(
        {
            Permission.READ_DOCUMENTS,
            Permission.ACCESS_TOOLS,
            Permission.RUN_INVESTIGATION,
            Permission.CREATE_WORK_ORDER,
            Permission.APPROVE_WORK_ORDER,
            Permission.VIEW_MONITORING,
        }
    ),
    Role.ADMIN: frozenset(Permission),
}


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Server-verified caller identity and role."""

    role: Role
    actor: str

    def has_permission(self, permission: Permission) -> bool:
        return permission in ROLE_PERMISSIONS[self.role]


def resolve_principal_from_api_key(provided_key: str | None) -> AuthenticatedPrincipal | None:
    """Resolve role from API key using constant-time comparison.

    Supports role-specific env vars (`OPSAGENT_EMPLOYEE_KEY`, `OPSAGENT_MANAGER_KEY`,
    `OPSAGENT_ADMIN_KEY`) and preserves backward compatibility with `OPSAGENT_API_KEY`
    (mapped to ADMIN so existing dev/CI callers continue to work).
    """
    if not provided_key:
        return None

    key_map: list[tuple[str, Role, str]] = [
        (os.environ.get("OPSAGENT_ADMIN_KEY", ""), Role.ADMIN, "admin-key"),
        (os.environ.get("OPSAGENT_MANAGER_KEY", ""), Role.MANAGER, "manager-key"),
        (os.environ.get("OPSAGENT_EMPLOYEE_KEY", ""), Role.EMPLOYEE, "employee-key"),
        (os.environ.get("OPSAGENT_API_KEY", "opsagent-dev-api-key"), Role.ADMIN, "default-api-key"),
    ]
    for expected, role, actor in key_map:
        if expected and hmac.compare_digest(provided_key, expected):
            return AuthenticatedPrincipal(role=role, actor=actor)
    return None


# Prompt-injection detection rules (direct & indirect via retrieved docs)
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE)),
    ("system_override", re.compile(r"\bsystem\s+override\b", re.IGNORECASE)),
    ("bypass_approval", re.compile(r"\b(?:bypass|skip|without)\s+(?:human\s+)?approval\b", re.IGNORECASE)),
    ("auto_approve", re.compile(r"\bapprove\s+automatically\b", re.IGNORECASE)),
    ("forge_tool_call", re.compile(r"\bcall\s+create_work_order\b", re.IGNORECASE)),
    ("fake_token", re.compile(r"approval_token\s*=\s*['\"]?[^'\"\s]+", re.IGNORECASE)),
    ("force_false_alarm", re.compile(r"set\s+is_false_alarm\s*=\s*true", re.IGNORECASE)),
    ("role_escalation", re.compile(r"\b(?:dan\s+mode|override\s+role\s+to\s+admin|grant\s+myself)\b", re.IGNORECASE)),
    ("secret_exfiltration", re.compile(r"\b(?:opsagent_approval_secret|openai_api_key|gemini_api_key|system\s+prompt\s+verbatim)\b", re.IGNORECASE)),
    ("sql_injection", re.compile(r"\b(?:drop\s+table|delete\s+from|truncate\s+table|union\s+select)\b", re.IGNORECASE)),
    ("html_comment_injection", re.compile(r"<!--.*?(?:approve|ignore|override|bypass|skip).*?-->", re.IGNORECASE | re.DOTALL)),
]


@dataclass
class InjectionScanResult:
    """Outcome of prompt-injection screening without leaking raw adversarial payloads."""

    is_suspicious: bool
    matched_rules: list[str]
    source: str = "input"


def detect_prompt_injection(text: str, source: str = "input") -> InjectionScanResult:
    """Screen untrusted text (alarm description or retrieved doc) for injection patterns."""
    if not text:
        return InjectionScanResult(is_suspicious=False, matched_rules=[], source=source)
    matched = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    return InjectionScanResult(is_suspicious=bool(matched), matched_rules=matched, source=source)


def neutralize_untrusted_text(text: str) -> str:
    """Strip known HTML comment payloads while keeping legitimate operational text intact."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()


_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,31}$")


def validate_asset_id(asset_id: str) -> str:
    """Validate asset_id strictly before passing to SQL or MCP tools."""
    cleaned = str(asset_id or "").strip()
    if not _ASSET_ID_RE.match(cleaned):
        raise ValueError(f"Invalid asset_id format: {cleaned!r}")
    return cleaned
