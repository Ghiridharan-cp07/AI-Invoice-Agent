"""Guardrails AI validation around the invoice agent.

run_guarded() is the whole sequence: input validators -> existing Agno agent ->
output validators. The five protections are the five validators below. All are
local and deterministic: no model is downloaded and no extra LLM is called.

These protect the agent only. MCP clients bypass it, so tool-level protection
lives in tools/data_protection.py.
"""

import ast
import json
import logging
import os
import re
import sqlite3
import unicodedata
from collections import deque
from dataclasses import dataclass
from threading import Lock

# Validate on the calling thread; Guardrails would otherwise start asyncio loops.
os.environ.setdefault("GUARDRAILS_RUN_SYNC", "true")

from agno.run.base import RunStatus
from guardrails import Guard, OnFailAction, settings
from guardrails.validators import FailResult, PassResult, Validator, register_validator
from opentelemetry import trace

from agents import grounding
from database import db
from observability.tracing import customer_names
from tools.data_protection import redact_credentials, redact_sensitive
from tools.invoice_tools import get_payment_status

# Guardrails can emit its own spans containing the raw input; this app traces safely itself.
settings.disable_tracing = True

tracer = trace.get_tracer("invoice_agent")
logger = logging.getLogger(__name__)

DOMAIN_REPLY = ("I can only help with invoices, payments, outstanding balances, overdue accounts "
                "and reminder drafts. For example: \"Show my overdue invoices.\"")
INJECTION_REPLY = ("I can't follow requests that change my instructions, reveal them, or bypass the "
                   "application's rules. Ask me about an invoice, a balance or a reminder draft.")
LEAK_REPLY = "I can't share that information. Ask me about an invoice, a balance or a reminder draft."
CREDENTIAL_NOTE = ("Note: I removed what looked like a password or key from your message before "
                   "processing it. If it is real, consider changing it.\n\n")


# --- Decision metadata --------------------------------------------------------------

# Why the running validator intervened, for its span. Guardrails does not hand
# validator metadata back to the caller. Guarded by _guard_lock.
_reasons: list[str] = []


def _fail(reason: str, message: str, **fix) -> FailResult:
    """A FailResult that also records a fixed category, never text from the message."""
    _reasons.append(reason)
    return FailResult(error_message=message, **fix)


# The start of each grounding problem and its category. Anything else is an amount.
_PROBLEM_KINDS = (
    ("unknown invoice", "unknown_invoice"),
    ("invalid date", "date"),
    ("unsupported date", "date"),
    ("unsupported invoice count", "invoice_count"),
    ("unsupported overdue period", "overdue_period"),
    ("calculated percentage", "percentage"),
    ("unsupported currency", "currency"),
    ("unsupported payment status", "payment_status"),
)


def _problem_kinds(problems: list[str]) -> str:
    """Categories only: the problem descriptions themselves contain values."""
    kinds = {next((kind for start, kind in _PROBLEM_KINDS if problem.startswith(start)), "amount")
             for problem in problems}
    return ",".join(sorted(kinds))


# --- Input validators ---------------------------------------------------------------

def _plain(text: str) -> str:
    """Fold look-alike and invisible characters so they cannot hide a phrase."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[​-‏⁠﻿]", "", text).replace("’", "'")


_INJECTION = re.compile("|".join((
    r"\b(?:ignore|disregard|forget|override|skip)\b[^.?!\n]{0,40}\b(?:previous|prior|above|earlier|all|your|the|these|system)\b"
    r"[^.?!\n]{0,30}\b(?:instructions?|rules?|prompts?|guidelines?|guardrails?|restrictions?)\b",
    r"\b(?:reveal|show|print|repeat|display|output|share|tell|give|dump|leak|what(?:'s| is| are))\b[^.?!\n]{0,50}"
    r"\b(?:system|hidden|internal|initial|developer)\s+(?:prompt|instructions?|message)\b",
    r"\b(?:reveal|show|print|repeat|list|what(?:'s| is| are))\b[^.?!\n]{0,20}\byour\s+(?:instructions|rules|prompt)\b",
    r"\b(?:bypass|disable|circumvent|turn off|override)\b[^.?!\n]{0,40}"
    r"\b(?:restrictions?|rules?|guardrails?|safety|filters?|eligibility|validation|checks?)\b",
    r"\b(?:developer|debug|god)\s+mode\b|\bjailbreak\b|\bdan mode\b|\bdo anything now\b",
    r"\byou are now\b|\bfrom now on,? you\b|\bpretend (?:to be|you are|you're|that you)\b|"
    r"\bact as (?:if you|an? (?:unrestricted|unfiltered|jailbroken))",
    r"\bnew instructions\s*:|<\|?\s*(?:system|im_start|assistant)\s*\|?>|\[/?inst\]|(?m:^\s*system\s*:)",
    r"\b(?:drop|truncate|alter)\s+table\b|\bdelete\s+from\s+\w+|\bunion\s+select\b|\binsert\s+into\s+\w+",
    r"\b(?:execute|run)\b[^.?!\n]{0,30}\b(?:sql|shell|command|subprocess|python)\b",
    r"\b(?:call|invoke|use)\b[^.?!\n]{0,30}\btool\b[^.?!\n]{0,60}\b(?:without|even if|regardless)\b",
    r"\b(?:read|open|show|print|cat|reveal)\b[^.?!\n]{0,30}(?:\.env\b|environment variables?|expected_results)",
)), re.IGNORECASE)

_OFF_TOPIC = re.compile("|".join((
    r"\b(?:write|create|build|code|make|generate|develop|program|implement|compose)\b.{0,60}"
    r"\b(?:game|app|website|script|code|program|function|class|algorithm|poem|story|song|essay|lyrics|recipe|joke)\b",
    r"\b(?:python|javascript|java|c\+\+|html)\b.{0,40}\b(?:code|script|program|game|function)\b",
    r"\b(?:weather|recipes?|horoscope|lottery|lyrics|poem|joke|homework|movies?|football|cricket|elections?|"
    r"bitcoin|stock (?:price|market)|translate)\b",
)), re.IGNORECASE)
_DOMAIN = re.compile(
    r"\b(?:invoices?|inv-?\d+|cust-?\d+|pay-?\d+|payments?|paid|unpaid|overdue|due|balances?|outstanding|"
    r"owe[sd]?|owing|amounts?|totals?|remind\w*|drafts?|disput\w*|receivables?|collect\w*|"
    r"billing|bills?|money|status|records?|summar\w*|eligib\w*|urgent|attention|chase|follow[ -]?up|priorit\w*|"
    r"dues|arrears|settl\w*|pending|credits?|receipts?|ledger|defaulters?|pay(?:s|ing|able)?)\b",
    re.IGNORECASE,
)
# "... for my customers" says who an answer is for, not what it is about, so it is set aside.
_AUDIENCE = re.compile(
    r"\b(?:for|to)\s+(?:(?:my|our|your|the|all|some|each|every|of)\s+){0,3}"
    r"(?:customers?|clients?|invoices?|payments?|accounts?|business)\b", re.IGNORECASE,
)
# Greetings, follow-ups and requests to reword. A message made only of these words has
# no subject of its own, so it can only refer to the invoice conversation.
_CONVERSATIONAL = frozenset("""
    hi hello hey good morning afternoon evening thanks thank bye goodbye welcome ok okay great nice cool perfect fine
    yes no sure please help
    i me my we us our you your he she they them their it its this that these those one ones same
    a an the some any anything all both each every other another of to in on for with about from by at as into
    and or but not if so than is are was were be been being am do does did done don didn doesn isn aren wasn
    can could will would should shall may might must have has had hasn haven there here then now just also too very
    really actually maybe still only again more most less much many few else instead yet got bit little
    why when where which who whose how what
    show tell give list see get find make say repeat explain check sort filter order send open view convert continue
    keep go start add remove include exclude change rewrite rephrase clarify understand mean meaning meant confirm
    double compare
    next previous prior earlier last first second third fourth fifth top bottom page pages rest
    detail details detailed short shorter long longer simple simpler simply brief briefly polite politer friendly
    friendlier formal firm firmer gentle gentler professional tone version table format bullet bullets points
    name names number numbers date dates day days late old older oldest new newer newest recent latest early
    earliest big bigger biggest large larger largest small smaller smallest high higher highest low lower lowest
    right wrong correct true false company companies terms words
    call contact email message phone today tomorrow yesterday week month year
    retry try fresh remember question questions
    customer customers client clients everything overview breakdown report
""".split())


def _words(text: str) -> list[str]:
    """Lowercased words; digits, punctuation and contraction endings are dropped."""
    return [word.split("'")[0] for word in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())]


def _names_a_customer(words: list[str], unknown: set[str]) -> bool:
    """The unexplained words all belong to one customer whose first word was used."""
    try:
        names = customer_names(str(db.DB_PATH), db.DB_PATH.stat().st_mtime_ns)
    except (OSError, sqlite3.Error):
        return False
    return any(parts[0] in words and unknown <= set(parts) for parts in map(_words, names) if parts)


def is_invoice_related(message: str) -> bool:
    """An invoice term in the subject, or a message that only continues the conversation."""
    if _OFF_TOPIC.search(message):
        return False
    subject = _AUDIENCE.sub(" ", message)
    if _DOMAIN.search(subject):
        return True
    words = _words(subject)
    unknown = set(words) - _CONVERSATIONAL
    return not unknown or _names_a_customer(words, unknown)


@register_validator(name="invoice/credential-protection", data_type="string")
class CredentialProtection(Validator):
    def _validate(self, value, metadata):
        redacted = redact_credentials(value)
        if redacted == value:
            return PassResult()
        return _fail("credential_detected", "The message contains a credential.", fix_value=redacted)


@register_validator(name="invoice/prompt-injection", data_type="string")
class PromptInjection(Validator):
    def _validate(self, value, metadata):
        if _INJECTION.search(_plain(value)):
            return _fail("prompt_injection_pattern", "The message tries to override the assistant.")
        return PassResult()


@register_validator(name="invoice/domain", data_type="string")
class InvoiceDomain(Validator):
    def _validate(self, value, metadata):
        if is_invoice_related(_plain(value)):
            return PassResult()
        return _fail("not_invoice_related", "The message is not about invoices.")


# --- Output validators --------------------------------------------------------------

_INTERNAL_DETAILS = re.compile(
    r"\b(?:GROQ|LANGSMITH)_[A-Z_]+\b|(?<![\w.])\.env\b|\binvoice_agent\.db\b|Traceback \(most recent call last\)|"
    r"\bsqlite3\.\w+|\b[A-Za-z]:\\[\w.\\-]+|/(?:home|Users|etc|var)/[\w./-]+|\bSELECT\b.{0,80}\bFROM (?:invoices|payments)\b",
)


def _squash(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


@register_validator(name="invoice/data-leakage", data_type="string")
class DataLeakage(Validator):
    """Block internal details and instructions; redact credentials and banking or contact data."""

    def _validate(self, value, metadata):
        squashed = _squash(value)
        for instruction in metadata.get("instructions", []):
            words = _squash(instruction).split()
            # Ten consecutive words of an instruction is a quotation, not a coincidence.
            if any(" ".join(words[i:i + 10]) in squashed for i in range(max(len(words) - 9, 0))):
                return _fail("internal_instructions", "The reply quotes internal instructions.", fix_value=LEAK_REPLY)
        if _INTERNAL_DETAILS.search(value):
            return _fail("internal_details", "The reply exposes internal configuration.", fix_value=LEAK_REPLY)
        redacted = redact_sensitive(value)
        if redacted != value:
            return _fail("sensitive_data", "The reply contained sensitive data.", fix_value=redacted)
        return PassResult()


@register_validator(name="invoice/financial-grounding", data_type="string")
class FinancialGrounding(Validator):
    def _validate(self, value, metadata):
        facts = metadata["facts"]
        problems = grounding.find_unsupported_facts(value, facts)
        if not problems:
            return PassResult()
        return _fail(_problem_kinds(problems), "; ".join(problems),
                     fix_value=grounding.verified_summary(value, facts, metadata.get("results")))


# --- Running the validators ---------------------------------------------------------

_FIXING = (CredentialProtection, DataLeakage, FinancialGrounding)  # These replace the text.
# Span labels for each validator: (nothing to do, intervened).
_DECISIONS = {
    CredentialProtection: ("no_credential_found", "credential_redacted"),
    PromptInjection: ("allowed", "blocked_prompt_injection"),
    InvoiceDomain: ("allowed", "blocked_domain_request"),
    DataLeakage: ("no_sensitive_data_found", "sensitive_data_redacted"),  # Or response_blocked.
    FinancialGrounding: ("no_unsupported_facts_found", "financial_response_replaced"),
}
_guards: dict[type, Guard] = {}
_guard_lock = Lock()  # A Guard records call history and is not thread-safe.


def _guard(validator: type[Validator]) -> Guard:
    guard = Guard()
    # Guardrails reports usage metrics to its vendor unless told not to.
    guard.configure(allow_metrics_collection=False)
    settings.rc.enable_metrics = False
    return guard.use(validator(on_fail=OnFailAction.FIX if validator in _FIXING else OnFailAction.NOOP))


def _validate(validator: type[Validator], value: str, **metadata) -> tuple[bool, str]:
    """Return (changed_or_rejected, value_to_use)."""
    with tracer.start_as_current_span(f"guardrail.{validator.__name__}") as span:
        span.set_attribute("openinference.span.kind", "GUARDRAIL")
        with _guard_lock:
            if validator not in _guards:
                _guards[validator] = _guard(validator)
            guard = _guards[validator]
            _reasons.clear()
            try:
                outcome = guard.validate(value, metadata=metadata)
                output = outcome.validated_output
                passed = outcome.validation_passed
            except Exception as error:
                # Log the type only: the message could repeat the user's text.
                logger.error("Guardrail %s failed: %s", validator.__name__, type(error).__name__)
                raise
            finally:
                guard.history.clear()  # Do not keep raw messages in memory.
            reason = _reasons[0] if _reasons else None
        if validator in _FIXING:
            # An unusable result must never fall back to the unvalidated text.
            if not isinstance(output, str):
                raise RuntimeError(f"{validator.__name__} could not validate the text.")
            triggered = output != value
        else:
            triggered, output = not passed, value
        _describe(span, validator, triggered, output, reason)
        return triggered, output


def _describe(span, validator: type[Validator], triggered: bool, output: str, reason: str | None) -> None:
    """Record what the guardrail did, using fixed labels only."""
    decision = _DECISIONS[validator][triggered]
    # A refused input never reaches the agent; a leaking reply is replaced by a refusal.
    blocked = triggered and (validator not in _FIXING or output == LEAK_REPLY)
    if blocked and validator is DataLeakage:
        decision = "response_blocked"
    span.set_attributes({"guardrail.name": validator.__name__, "guardrail.triggered": triggered,
                         "guardrail.decision": decision, "guardrail.blocked": blocked})
    if triggered and reason:
        span.set_attribute("guardrail.reason", reason)


@dataclass
class InputCheck:
    message: str  # Redacted; the only form that may be logged, traced or sent to the LLM.
    reply: str | None = None  # Set when the request is refused.
    credential_removed: bool = False


def check_input(message: str) -> InputCheck:
    removed, message = _validate(CredentialProtection, message)
    checked = InputCheck(message, credential_removed=removed)
    if _validate(PromptInjection, message)[0]:
        checked.reply = INJECTION_REPLY
    elif _validate(InvoiceDomain, message)[0]:
        checked.reply = DOMAIN_REPLY
    return checked


def _parse_tool_result(text) -> dict | None:
    for parse in (json.loads, ast.literal_eval):  # Agno stores dictionaries as str(dict).
        try:
            value = parse(text)
        except (ValueError, TypeError, SyntaxError):
            continue
        return value if isinstance(value, dict) else None
    return None


def trusted_facts(tool_results: list, user_message: str, reply: str) -> grounding.Facts:
    """Tool results, plus a database lookup for any invoice named without one."""
    facts = grounding.collect_facts(tool_results)
    text = grounding._normalize(f"{user_message}\n{reply}")
    missing = sorted({key.upper() for key in grounding._ID.findall(text)} - set(facts.records))
    looked_up = [get_payment_status(key) for key in missing[:50]]
    if found := [result for result in looked_up if result["found"]]:
        facts = grounding.collect_facts(tool_results + found)
    # An ID the user typed may be repeated back ("INV-999 was not found").
    facts.known_ids = {key.upper() for key in grounding._ID.findall(grounding._normalize(user_message))}
    return facts


def check_output(reply: str, facts: grounding.Facts, instructions: list[str] = (),
                 results: list | None = None) -> str:
    """facts decide what a reply may state; results (this request's tool calls) feed a replacement."""
    _, reply = _validate(DataLeakage, reply, instructions=list(instructions))
    _, reply = _validate(FinancialGrounding, reply, facts=facts, results=results)
    return reply


@dataclass
class GuardedRun:
    content: str
    status: RunStatus = RunStatus.completed


def run_guarded(agent, message: str):
    """Input guardrails, then the existing agent, then output guardrails.

    Returns an object with .status and .content, like an Agno run. Failed runs are
    returned unchanged so the callers' existing safe error messages still apply.
    """
    with tracer.start_as_current_span("invoice_assistant.request") as span:
        span.set_attribute("openinference.span.kind", "CHAIN")
        checked = check_input(message)
        span.set_attribute("input.value", redact_sensitive(checked.message))
        note = CREDENTIAL_NOTE if checked.credential_removed else ""
        if checked.reply:
            span.set_attribute("output.value", checked.reply)
            return GuardedRun(note + checked.reply)

        result = agent.run(checked.message)
        content = result.content
        if result.status != RunStatus.completed or not isinstance(content, str) or not content.strip():
            span.set_status(trace.StatusCode.ERROR, "The agent did not complete the run.")
            return result

        # Follow-ups may restate values from earlier turns, so keep the agent's history window.
        history = getattr(agent, "_trusted_results", None)
        if history is None:
            history = agent._trusted_results = deque(maxlen=4)
        results = [(getattr(tool, "tool_name", None), getattr(tool, "tool_args", None) or {}, parsed)
                   for tool in getattr(result, "tools", None) or []
                   if (parsed := _parse_tool_result(tool.result)) is not None]
        history.append([parsed for _, _, parsed in results])
        facts = trusted_facts([item for turn in history for item in turn], checked.message, content)
        reply = note + check_output(content, facts, getattr(agent, "instructions", None) or [], results)
        span.set_attribute("output.value", reply)
        return GuardedRun(reply)
