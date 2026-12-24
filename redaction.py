"""Redaction of secrets and personal data before anything is logged.

Applied to (1) the run records served by /logs and (2) every entry shipped to
Datadog. Layers:
  1. literal values of this service's own secrets (env vars) are replaced;
  2. `key=value` / `"key": "value"` pairs whose key looks sensitive;
  3. well-known token formats (Bearer, Groq/OpenAI/Google/GitHub/AWS/Slack keys, JWTs);
  4. credentials inside URLs;
  5. personal data: emails, phone numbers, card numbers, SSNs.

Redaction is best-effort pattern matching; it cannot guarantee that free-form
text is free of sensitive data. Prompts, model replies and tool results are never logged at all.
"""
from __future__ import annotations

import os
import re
from typing import Any

REDACTED = "[REDACTED]"

# Env vars whose *values* must never appear in logs.
_SECRET_ENV_VARS = (
    "GROQ_API_KEY", "DD_API_KEY", "DD_APP_KEY", "AGENT_API_KEY", "LOGS_API_KEY",
)

_KEY_NAMES = (
    r"api[_-]?key|apikey|x-api-key|dd-api-key|app[_-]?id|appid|password|passwd|pwd|"
    r"secret|token|authorization|auth|credentials?|cookie|private[_-]?key|"
    r"access[_-]?key|client[_-]?secret|ssn|card[_-]?number|cvv"
)
# suffix-anchored so "access_token"/"x-api-key" match but "total_tokens"/"author" do not
SENSITIVE_KEY_RE = re.compile(rf"(?:^|[_.-])(?:{_KEY_NAMES})$", re.I)

# key = value, key: value, "key": "value", 'key': 'value', ?key=value&...
_KV_RE = re.compile(
    rf"""(?ix)
    (?P<k>['"]?\b(?:[\w-]*?(?:{_KEY_NAMES})[\w-]*)['"]?\s*[:=]\s*)
    (?P<q>['"]?)
    (?P<v>[^\s,'"&}}\])]+)
    """
)

_TOKEN_PATTERNS = [
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),                 # Groq
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),                # OpenAI/Anthropic style
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),               # Google
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),           # GitHub
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),         # Slack
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),          # AWS
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # JWT
    re.compile(r"\b[0-9a-f]{32}\b"),                       # 32-hex keys (e.g. Datadog)
]
_URL_CREDS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE_RES = [
    re.compile(r"(?<![\w+])\+\d[\d\s().-]{8,14}\d(?!\d)"),
    re.compile(r"(?<!\d)(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)"),
]


def _is_card(text: str) -> bool:
    """13-19 digits with a valid Luhn checksum (so ids and long numbers are not mangled)."""
    digits = [int(c) for c in re.sub(r"\D", "", text)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _secret_values() -> list[str]:
    vals = [os.getenv(n, "") for n in _SECRET_ENV_VARS]
    # short values (e.g. a 3-char username) would shred ordinary text
    return sorted({v for v in vals if len(v) >= 6}, key=len, reverse=True)


def sanitize(text: Any) -> str:
    """Return `text` as a string with secrets and personal data replaced."""
    s = text if isinstance(text, str) else str(text)
    for secret in _secret_values():
        s = s.replace(secret, REDACTED)
    s = _URL_CREDS_RE.sub(lambda m: f"{m.group(1)}{REDACTED}@", s)
    s = _KV_RE.sub(lambda m: f"{m.group('k')}{m.group('q')}{REDACTED}", s)
    for pat in _TOKEN_PATTERNS:
        s = pat.sub(REDACTED, s)
    s = _EMAIL_RE.sub("[REDACTED_EMAIL]", s)
    s = _SSN_RE.sub("[REDACTED_SSN]", s)
    s = _CARD_RE.sub(lambda m: "[REDACTED_CARD]" if _is_card(m.group()) else m.group(), s)
    for pat in _PHONE_RES:
        s = pat.sub("[REDACTED_PHONE]", s)
    return s


def scrub_obj(obj: Any) -> Any:
    """Deep-copy `obj` (dict/list/str/...) with sensitive keys and values redacted."""
    if isinstance(obj, dict):
        return {
            k: (REDACTED if isinstance(k, str) and SENSITIVE_KEY_RE.search(k) and v not in (None, "")
                else scrub_obj(v))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v) for v in obj]
    if isinstance(obj, str):
        # our own run/task/call ids are UUIDs: never rewrite them (log lookups depend on them)
        return obj if _UUID_RE.match(obj) else sanitize(obj)
    return obj


class _ConsoleFilter:
    """logging.Filter that scrubs every console log line, including tracebacks."""

    def filter(self, record) -> bool:
        record.msg, record.args = sanitize(record.getMessage()), ()
        if record.exc_info and not record.exc_text:
            import traceback
            record.exc_text = sanitize("".join(traceback.format_exception(*record.exc_info)))
        return True


def install_log_redaction() -> None:
    import logging
    for handler in logging.getLogger().handlers:
        handler.addFilter(_ConsoleFilter())
    # httpx logs full request URLs at INFO (e.g. API keys in query strings)
    logging.getLogger("httpx").setLevel(logging.WARNING)
