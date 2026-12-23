"""Tool-layer data protection shared by the agent, the MCP server and tracing.

Pure Python with no framework imports: what may leave a tool, how secrets are
redacted, and which tool arguments are acceptable.
"""

import os
import re
from typing import Any

REDACTED = "[REDACTED]"

# The only fields a tool result may carry out to an LLM or an MCP client. Anything
# else (customer_email today, or a column added later) is dropped by default.
ALLOWED_RESULT_FIELDS = frozenset("""
    found as_of error eligible draft sent invoice reason invoices payments count
    invoice_id customer_id customer_name invoice_date due_date currency total_amount dispute_status
    payment_id payment_date paid_amount total_paid outstanding_amount credit_amount payment_status
    overdue_days is_overdue has_open_dispute reminder_eligible reminder_reasons
    status_counts paid partial unpaid reminder_eligible_count totals_by_currency
    page page_size returned_count total_pages has_more next_page
""".split())

_SECRET_VALUES = (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    r"\b(?:gsk_|lsv2_(?:pt|sk)_|sk-)[A-Za-z0-9_-]{16,}",  # Groq, LangSmith, OpenAI/Anthropic
    r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bAIza[0-9A-Za-z_-]{30,}",
    r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}",  # JSON web token
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}",
)
_SECRET_PATTERN = re.compile("|".join(_SECRET_VALUES), re.DOTALL)

# "password: hunter2", "my api key is abc123", "DB_PASSWORD=x", "https://user:pass@host".
# Only the value is replaced; invoice IDs and payment references are never labelled this way.
_LABELLED_SECRET = re.compile(
    r"(?P<label>(?:\b|_)(?:password|passwd|pwd|passcode|pin\s+code|api[\s_-]?key|secret(?:[\s_-]?key)?|"
    r"(?:access|auth|refresh|session|bearer)[\s_-]?token|token|client[\s_-]?secret|credentials?|otp|cvv)"
    r"[\"']?(?:\s*[:=]\s*|\s+(?:is|was)\s+)[\"']?)"
    r"(?P<value>[^\s\"',;]{3,})",
    re.IGNORECASE,
)
# "password TestPassword123", "password for the portal is X", "Password - X", "X is my password".
# Words and punctuation may sit between label and value here, so the value has to look like one:
# six or more characters mixing letters with digits or symbols, and not an ID or email address.
_LABEL_WORDS = (r"(?:password|passwd|pwd|passcode|pin\s+code|api[\s_-]?key|secret(?:[\s_-]?key)?|"
                r"(?:access|auth|refresh|session|bearer)[\s_-]?token|token|client[\s_-]?secret|credentials?|otp|cvv)")
_EMAIL_TEXT = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w])"
_CHARACTER = r"[^\s\"'`,;*\\<>()\[\]{}|]"
_SECRET_LOOKING = (rf"(?!(?:INV|CUST|PAY|UTR)-?\d)(?!{_EMAIL_TEXT})"
                   rf"(?!(?:INR|USD|EUR|GBP|Rs\.?)\d|\d[\d.]*(?:INR|USD|EUR|GBP)\b)(?={_CHARACTER}*[A-Za-z])"
                   rf"(?={_CHARACTER}*[0-9!@#$%^&+=]){_CHARACTER}{{6,}}")
_GAP = r"[\s:=|>*_`\"'()\[\]\\\-–—→]+"  # Never a full stop or comma: the next sentence is not the value.
_SEPARATED_SECRET = re.compile(
    rf"(?P<label>(?:\b|_){_LABEL_WORDS}(?:{_GAP}(?:{_EMAIL_TEXT}|[A-Za-z]+)){{0,6}}?{_GAP})"
    rf"(?P<value>{_SECRET_LOOKING})",
    re.IGNORECASE,
)
_SECRET_THEN_LABEL = re.compile(
    rf"(?<![\w@.-]){_SECRET_LOOKING}(?=[\"'`]?\s+(?:is|as)\s+(?:my|the|our)\s+(?:new\s+|current\s+)?{_LABEL_WORDS}\b)",
    re.IGNORECASE,
)
_URL_PASSWORD = re.compile(r"(?P<label>\b[a-z][a-z0-9+.-]*://[^/\s:@]+:)(?P<value>[^/\s@]+)(?=@)", re.IGNORECASE)
# Words that follow "password is ..." in ordinary sentences and are not secrets.
_NOT_SECRETS = frozenset("""
    wrong not incorrect correct expired missing required invalid the safe secure needed
    reset changed forgotten lost blank empty set unknown shared protected redacted
""".split())

_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_ACCOUNT = re.compile(
    r"(?P<label>\b(?:account|a/c|acct|routing|swift|sort\s*code)(?:\s*(?:number|no\.?|code|#))?"
    r"(?:\s*[:=#]\s*|\s+is\s+|\s+))(?P<value>\d[\d -]{5,}\d)",
    re.IGNORECASE,
)
# Contiguous or conventionally grouped only, so adjacent dates and amounts never qualify.
_CARD = re.compile(r"\b(?:\d{13,19}|\d{4}([ -])\d{4}\1\d{4}\1\d{4}|\d{4}([ -])\d{6}\2\d{5})\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_INVOICE_ID = re.compile(r"INV-\d{1,10}", re.IGNORECASE)


def _replace_value(match: re.Match) -> str:
    value = match.group("value")
    if value.strip(".?!)").lower() in _NOT_SECRETS or value.startswith(REDACTED[:-1]):
        return match.group(0)
    return match.group("label") + REDACTED


def redact_credentials(text: str) -> str:
    """Replace passwords, API keys and tokens; leave ordinary business text alone."""
    for name in ("GROQ_API_KEY", "LANGSMITH_API_KEY"):
        value = os.getenv(name, "")
        if len(value) >= 8:
            text = text.replace(value, REDACTED)
    text = _SECRET_PATTERN.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(_replace_value, text)
    text = _LABELLED_SECRET.sub(_replace_value, text)
    text = _SEPARATED_SECRET.sub(_replace_value, text)
    return _SECRET_THEN_LABEL.sub(REDACTED, text)


def _passes_luhn(digits: str) -> bool:
    total = 0
    for position, digit in enumerate(reversed(digits)):
        number = int(digit) * (2 if position % 2 else 1)
        total += number - 9 if number > 9 else number
    return total % 10 == 0


def redact_sensitive(text: str) -> str:
    """Credentials plus banking details, card numbers and email addresses."""
    text = redact_credentials(text)
    text = _ACCOUNT.sub(lambda match: match.group("label") + REDACTED, text)
    text = _IBAN.sub(REDACTED, text)
    text = _IFSC.sub(REDACTED, text)
    text = _CARD.sub(lambda match: REDACTED if _passes_luhn(re.sub(r"\D", "", match.group(0))) else match.group(0), text)
    return _EMAIL.sub(REDACTED, text)


def protect_tool_result(value: Any) -> Any:
    """Minimize a tool result to allowed fields and redact anything sensitive inside its text."""
    if isinstance(value, dict):
        return {
            key: (
                # Currency codes are data-dependent keys, so they are not in the field list.
                {currency: protect_tool_result(totals) for currency, totals in item.items()}
                if key == "totals_by_currency" else protect_tool_result(item)
            )
            for key, item in value.items() if key in ALLOWED_RESULT_FIELDS
        }
    if isinstance(value, list):
        return [protect_tool_result(item) for item in value]
    return redact_sensitive(value) if isinstance(value, str) else value


def is_invoice_id(value: str) -> bool:
    return isinstance(value, str) and _INVOICE_ID.fullmatch(value.strip()) is not None
