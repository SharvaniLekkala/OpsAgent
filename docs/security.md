# Security, Privacy & Responsible AI (`docs/security.md`)

## 1. PII Protection (`src/opsagent/privacy.py`)

- **Primary engine**: Microsoft Presidio (`presidio-analyzer` + `presidio-anonymizer`) when installed.
- **Fallback engine**: Conservative deterministic regex detectors covering `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SSN`, `CREDIT_CARD` (Luhn-validated), `IP_ADDRESS` (octet-validated), `API_KEY`, and titled/labeled `PERSON`.
- **Operational identifier preservation**: Explicitly skips HVAC asset and ticket IDs (`AHU-1`, `CH-1`, `VAV-101`, `PUMP-1`, `ALM-001`, `MERV-13`) so diagnosis is never silently corrupted.
- **Policies** (`PII_POLICY`): `mask` (default), `redact`, `audit_only`, `disabled`.
- **External provider gate** (`PII_MASK_EXTERNAL_ONLY=true`): Automatically masks PII before sending alarm text or runbook content to external LLM providers (`openai`, `gemini`). Audit logs and structured JSON logs always apply `sanitize_for_log()`.

### Known Limitations (False Positives / Negatives)
- Regex fallback detects `PERSON` only when preceded by titles/labels (`Mr.`, `Contact:`, `Caller:`, `Technician:`) to avoid redacting equipment terms; unprefixed person names require Presidio's NER model.
- Custom internal asset codes outside the allowlist regex could potentially match numeric patterns if formatted like phone numbers or SSNs.

## 2. Role-Based Access Control (`src/opsagent/security.py`)

Authentication uses constant-time `hmac.compare_digest` against environment-configured keys:

| Env Var | Role | Permissions |
|---|---|---|
| `OPSAGENT_EMPLOYEE_KEY` | `employee` | `read_documents`, `access_tools`, `run_investigation` |
| `OPSAGENT_MANAGER_KEY` | `manager` | Employee permissions + `create_work_order`, `approve_work_order`, `view_monitoring` |
| `OPSAGENT_ADMIN_KEY` | `admin` | All permissions including `manage_config` (`POST /v1/providers/select`) |
| `OPSAGENT_API_KEY` | `admin` (legacy default) | Backward compatibility for existing local dev/CI callers |

All authorization checks are enforced **server-side** via FastAPI dependencies — never solely in React and never delegated to an LLM.

## 3. Cryptographic Write Gate (`src/opsagent/mcp_server.py`)

- `generate_approval_token()` signs `asset_id:root_cause:priority:timestamp` with HMAC-SHA256 using a dynamically read `OPSAGENT_APPROVAL_SECRET` (rotating the secret immediately invalidates prior tokens).
- `verify_approval_token()` rejects missing, malformed, payload-mismatched, expired (`>7200s`), and future-dated (`>60s` clock skew) tokens.
- Human edit actions in `node_human_approval` allowlist only `title`, `summary`, `priority`, and `steps`, validated through Pydantic `WorkOrder.model_validate()`, preventing token or `asset_id` tampering.
- `validate_asset_id()` rejects SQL/command injection strings before database calls.

## 4. Prompt-Injection Defense

- Direct injection (`alarm_description`) and indirect injection (`runbook_sections`) are screened via `detect_prompt_injection()`, HTML comment payloads are neutralized via `neutralize_untrusted_text()`, and security counters increment without logging raw adversarial payloads.
- Even if an LLM were tricked, the MCP server rejects `create_work_order` without a valid HMAC token.

## 5. Automated Security Test Coverage (`tests/test_security.py`, `tests/test_observability_api.py`)

Run with:
```bash
pytest tests/test_security.py tests/test_observability_api.py -v
```
Covers PII masking/preservation, external LLM masking, direct & indirect injection detection, expired/future/tampered/rotated HMAC tokens, edit allowlist enforcement, RBAC role separation on API endpoints, audit-log sanitization, malformed LLM fallback, and asset ID validation.
