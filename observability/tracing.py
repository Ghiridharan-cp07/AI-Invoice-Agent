"""OpenTelemetry setup, redacted export to LangSmith, and tool/database spans.

Without LANGSMITH_TRACING=true nothing is configured and every span below is a
no-op, so the application behaves exactly as before.
"""

import ast
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from tools.data_protection import REDACTED, redact_sensitive

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENDPOINT = "https://api.smith.langchain.com"
DEFAULT_PROJECT = "ai-invoice-agent"

logger = logging.getLogger(__name__)  # Unconfigured logging writes warnings to stderr.
tracer = trace.get_tracer("invoice_agent")

_provider: TracerProvider | None = None
_setup_lock = Lock()
_current_tool: ContextVar[str | None] = ContextVar("invoice_tool", default=None)


# --- Setup --------------------------------------------------------------------------

def _load_tracing_settings() -> None:
    """Read only the tracing variables from .env; other settings are left alone."""
    for key, value in dotenv_values(PROJECT_ROOT / ".env", interpolate=False).items():
        if key.startswith(("LANGSMITH_", "OPENINFERENCE_")) and value is not None:
            os.environ.setdefault(key, value)


def setup_tracing(service_name: str = "invoice-agent", instrument_agent: bool = True) -> bool:
    """Configure tracing once per process. Return True when spans will be exported."""
    global _provider
    with _setup_lock:
        if _provider is not None:
            return True
        # An explicit "false" in the environment wins, and .env is not even read.
        if os.getenv("LANGSMITH_TRACING", "").strip().lower() in {"false", "0", "no", "off"}:
            return False
        _load_tracing_settings()
        if os.getenv("LANGSMITH_TRACING", "").strip().lower() != "true":
            return False
        api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
        if not api_key or api_key.lower().startswith(("your_", "placeholder")):
            logger.warning("Tracing is off: set LANGSMITH_API_KEY in .env or the environment.")
            return False

        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = (os.getenv("LANGSMITH_ENDPOINT", "").strip() or DEFAULT_ENDPOINT).rstrip("/")
        exporter = OTLPSpanExporter(
            endpoint=f"{endpoint}/otel/v1/traces",
            headers={"x-api-key": api_key,
                     "Langsmith-Project": os.getenv("LANGSMITH_PROJECT", "").strip() or DEFAULT_PROJECT},
        )
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):  # Never replace an existing provider.
            provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
            trace.set_tracer_provider(provider)
        provider.add_span_processor(BatchSpanProcessor(RedactingExporter(exporter)))
        if instrument_agent:  # Spans for agent runs, Groq model calls and tool calls.
            # The instrumentor imports every agno.models module, LiteLLM's included, and LiteLLM's
            # default DEV mode loads the whole .env at import. Only tracing settings are read (QA-L3).
            previous_mode = os.environ.get("LITELLM_MODE")
            os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
            try:
                from openinference.instrumentation.agno import AgnoInstrumentor

                AgnoInstrumentor().instrument(tracer_provider=provider)
            finally:
                if previous_mode is None:
                    os.environ.pop("LITELLM_MODE", None)
        _provider = provider
        return True


def flush_tracing() -> None:
    """Send buffered spans now (the SDK also does this when the process exits)."""
    if _provider is not None:
        _provider.force_flush()


# --- Redaction before export --------------------------------------------------------

_AMOUNT_KEYS = ("total_amount", "total_paid", "outstanding_amount", "paid_amount", "credit_amount")
_AMOUNT_FIELD = re.compile(
    r"((?:" + "|".join(_AMOUNT_KEYS) + r")\\*[\"']?\s*[:=]\s*\\*[\"']?)"
    r"\d[\d,]*(?:\.\d+)?"
)
# Newlines and tabs as written inside JSON or str(dict) text.
_ESCAPES = re.compile(r"((?:\\+[nrt])+)")
_NAME_FIELD = re.compile(r"(customer_name\\*[\"']?\s*:\s*\\*[\"'])[^\"'\\]+")
_GROUP_SPACES = "\u00a0\u2007\u2009\u202f"  # No-break and thin spaces that group digits: "63\u202f700".
_COUNT_WORDS = (r"(?:(?:overdue|unpaid|paid|partially|partial|eligible|outstanding|matching|open|disputed)\s+){0,2}"
                r"(?:invoices?|days?|payments?|customers?|records?|pages?)\b")
_MONEY = re.compile(
    rf"(?:₹|\$|€|£|\bINR\b|\bUSD\b|\bRs\.?)\s*\d(?:[\d,]|[{_GROUP_SPACES}](?=\d{{3}}))*(?:\.\d+)?|"  # INR 6700, ₹ 1 558 800.00
    r"\b\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b|\b\d+\.\d{2}\b|"  # 68,100 and 6700.00
    # 63 700 grouped with a narrow space, but not a count such as "12 065 overdue invoices" (QA-M2).
    rf"\b\d{{1,3}}(?:[{_GROUP_SPACES}]\d{{3}})+(?![{_GROUP_SPACES}]?\d)(?:\.\d+)?\b(?!\s*{_COUNT_WORDS})|"
    r"\b\d+(?:\.\d+)?(?=\s?(?:INR|USD|EUR|GBP)\b)"  # 69100 INR
)
# A provider error body ({"error": {"message": ...}}) carries the organisation ID and quota details:
# keep its type and code, drop the message (QA-L2).
_PROVIDER_ERROR = re.compile(r"[\"']error[\"']\s*:\s*\{|Error code: \d{3}")
_ERROR_MESSAGE = re.compile(r"((\\?[\"'])message\2\s*:\s*)(\\?[\"'])(?:\\.|(?!\3).)*?\3", re.DOTALL)
_ORGANISATION_ID = re.compile(r"\borg_[A-Za-z0-9]{8,}\b")


# A password typed on its own ("TestPassword123") has no label to find it by. Trace-only and
# deliberately narrow: one word of 8+ characters mixing upper case, lower case and digits.
# Anything joined by - _ / \ or . (IDs, model names, paths) is left alone.
_STANDALONE_SECRET = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"(?=[A-Za-z0-9!@#$%^&*+]{8})"
    r"(?=[A-Za-z0-9!@#$%^&*+]*?[a-z])(?=[A-Za-z0-9!@#$%^&*+]*?[A-Z])(?=[A-Za-z0-9!@#$%^&*+]*?[0-9])"
    r"[A-Za-z0-9!@#$%^&*+]+"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9])"
)


@lru_cache(maxsize=4)
def customer_names(path: str, modified: int) -> tuple[str, ...]:
    """Known customer names, read directly (no span) and refreshed when the file changes."""
    connection = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        names = [row[0] for row in connection.execute("SELECT DISTINCT customer_name FROM invoices")]
    finally:
        connection.close()
    # Lowercased, longest first so "Acme Trading Co" is replaced before "Acme Trading".
    return tuple(sorted((name.lower() for name in names if len(name) >= 3), key=len, reverse=True))


def _mask_patterns(text: str) -> str:
    if _PROVIDER_ERROR.search(text):
        text = _ERROR_MESSAGE.sub(lambda m: f"{m[1]}{m[3]}[provider message removed]{m[3]}", text)
    text = _ORGANISATION_ID.sub("[ORGANISATION]", text)
    text = _STANDALONE_SECRET.sub(REDACTED, redact_sensitive(text))
    text = _AMOUNT_FIELD.sub(r"\1[AMOUNT]", text)
    text = _NAME_FIELD.sub(r"\1[CUSTOMER]", text)
    return _MONEY.sub("[AMOUNT]", text)


def mask(text: str) -> str:
    """Remove secrets, contact and bank data, customer names and money from a span value."""
    # In "\n6700.00" nothing separates the escape from the digits. Show the patterns real
    # whitespace there (unit separators, one length per distinct escape), then restore it.
    escapes: list[str] = []

    def hide(match: re.Match) -> str:
        if match[0] not in escapes:
            escapes.append(match[0])
        return "\x1f" * (escapes.index(match[0]) + 1)

    if "\\" in text and "\x1f" not in text:
        text = _ESCAPES.sub(hide, text)
    text = _mask_patterns(text)
    if escapes:
        text = re.sub("\x1f+", lambda match: escapes[len(match[0]) - 1], text)
    try:
        from database import db  # Imported here because database imports this module.

        names = customer_names(str(db.DB_PATH), Path(db.DB_PATH).stat().st_mtime_ns)
    except (OSError, sqlite3.Error):
        return text
    lowered = text.lower()
    for name in names:
        if name in lowered:  # Much faster than one regular expression over every name.
            text = re.sub(re.escape(name), "[CUSTOMER]", text, flags=re.IGNORECASE)
    return text


def _mask_attributes(attributes) -> dict:
    return {
        key: mask(value) if isinstance(value, str)
        else [mask(item) if isinstance(item, str) else item for item in value] if isinstance(value, (list, tuple))
        else value
        for key, value in (attributes or {}).items()
    }


def _mask_value(value, key=None):
    """mask() for a parsed tool result: the same rules, applied without breaking its structure."""
    if isinstance(value, dict):
        return {name: _mask_value(item, name) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mask_value(item, key) for item in value]
    if key in _AMOUNT_KEYS and value is not None:
        return "[AMOUNT]"
    if key == "customer_name" and value:
        return "[CUSTOMER]"
    return mask(value) if isinstance(value, str) else value


def _tool_result_json(output) -> str | None:
    """Agno records a tool result as str(dict). Return it as masked JSON, or None to leave it."""
    if not isinstance(output, str):
        return None
    try:
        value = ast.literal_eval(output)
        if not isinstance(value, (dict, list)):
            return None
        result = mask(json.dumps(_mask_value(value), ensure_ascii=False, allow_nan=False))
        json.loads(result)  # Masking the whole document must not have broken it.
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None
    return result


def _export_attributes(attributes) -> dict:
    masked = _mask_attributes(attributes)
    if masked.get("openinference.span.kind") == "TOOL":
        # Parsed from the unmasked value: placeholders would stop str(dict) from parsing.
        if result := _tool_result_json(attributes.get("output.value")):
            masked.update({"output.value": result, "output.mime_type": "application/json"})
    # LangSmith documents this prefix for custom metadata; the plain names stay for other backends.
    masked.update({f"langsmith.metadata.{key}": value for key, value in masked.items() if key.startswith("guardrail.")})
    return masked


class RedactingExporter(SpanExporter):
    """Pass a masked copy of every span to the real exporter."""

    def __init__(self, exporter: SpanExporter):
        self.exporter = exporter

    def export(self, spans):
        masked = []
        for span in spans:
            status = span.status
            if status.description:
                status = trace.Status(status.status_code, mask(status.description))
            masked.append(ReadableSpan(
                name=span.name, context=span.context, parent=span.parent, resource=span.resource,
                attributes=_export_attributes(span.attributes), kind=span.kind, status=status, links=span.links,
                events=[Event(e.name, _mask_attributes(e.attributes), e.timestamp) for e in span.events],
                start_time=span.start_time, end_time=span.end_time,
                instrumentation_scope=span.instrumentation_scope,
            ))
        return self.exporter.export(masked)

    def shutdown(self):
        self.exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30_000):
        return self.exporter.force_flush(timeout_millis)


# --- Spans for the existing tools and database layer --------------------------------

@contextmanager
def _timed_span(name: str):
    """A span with a precise duration: on Windows the default clock ticks only every ~16 ms."""
    start, began = time.time_ns(), time.perf_counter_ns()
    span = tracer.start_span(name, start_time=start)
    try:
        with trace.use_span(span, end_on_exit=False):  # Also records exceptions and error status.
            yield span
    finally:
        span.end(end_time=start + time.perf_counter_ns() - began)


def traced_tool(function):
    """Span around an invoice tool, so its database spans show which tool started them."""

    @wraps(function)  # Keeps the signature and docstring that Agno and MCP read.
    def wrapper(*args, **kwargs):
        name = _current_tool.get() or function.__name__
        token = _current_tool.set(name)  # A nested call keeps the outer tool's name.
        try:
            with _timed_span(f"invoice_tools.{function.__name__}") as span:
                span.set_attribute("openinference.span.kind", "CHAIN")
                span.set_attribute("invoice.tool", name)
                return function(*args, **kwargs)
        finally:
            _current_tool.reset(token)

    return wrapper


@contextmanager
def database_span(operation: str, statement: str | None = None, parameters=()):
    """Span for one database execution. Parameter values are never recorded."""
    with _timed_span(f"db.{operation}") as span:
        if span.is_recording():
            span.set_attributes({"db.system": "sqlite", "db.operation.name": operation,
                                 "invoice.tool": _current_tool.get() or "none"})
            if statement:
                statement = " ".join(statement.split())
                span.set_attributes({"db.query.text": statement, "db.query.parameter_count": len(parameters),
                                     "db.query.type": statement.split(None, 1)[0].upper()})
        yield span
