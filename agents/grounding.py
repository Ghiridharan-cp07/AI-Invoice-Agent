"""Deterministic check that the financial facts in a reply match trusted tool results.

No LLM is involved and nothing is recalculated: every invoice ID, amount, date,
status, overdue period and invoice count found in the reply must already appear
in what the invoice tools returned.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

from tools.data_protection import redact_sensitive

MONEY_FIELDS = ("total_amount", "total_paid", "outstanding_amount", "credit_amount")


@dataclass
class Facts:
    """Values taken from tool results. Records are keyed by invoice ID."""

    records: dict[str, dict] = field(default_factory=dict)
    totals: dict[str, set] = field(default_factory=dict)
    currencies: set = field(default_factory=set)
    dates: set = field(default_factory=set)
    counts: set = field(default_factory=set)
    # IDs the reply may name without having a record, such as an ID that was not found.
    known_ids: set = field(default_factory=set)


def _parse_date(value: str) -> date | None:
    for pattern in ("%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            pass
    return None


def _money(value) -> Decimal:
    return Decimal(str(value).replace(",", ""))


def collect_facts(results: list) -> Facts:
    """Walk tool result dictionaries and index everything a reply is allowed to state."""
    facts = Facts(dates={date.today()})

    def walk(value) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
            return
        if not isinstance(value, dict):
            return
        if "invoice_id" in value and ("total_amount" in value or "paid_amount" in value):
            record = facts.records.setdefault(str(value["invoice_id"]).upper(), {"payments": set()})
            if "paid_amount" in value:
                record["payments"].add(_money(value["paid_amount"]))
            else:
                record.update({key: item for key, item in value.items() if key != "payments"})
        if "currency" in value:
            facts.currencies.add(value["currency"])
        for key in ("as_of", "due_date", "invoice_date", "payment_date"):
            if isinstance(value.get(key), str) and _parse_date(value[key]):
                facts.dates.add(_parse_date(value[key]))
        for key in ("count", "reminder_eligible_count", "returned_count", "page", "page_size", "total_pages", "next_page"):
            if isinstance(value.get(key), int):
                facts.counts.add(value[key])
        facts.counts.update(value.get("status_counts", {}).values())
        for currency, totals in value.get("totals_by_currency", {}).items():
            facts.currencies.add(currency)
            for key, amount in totals.items():
                facts.totals.setdefault(key, set()).add(_money(amount))
        for item in value.values():
            walk(item)

    walk(results)
    facts.counts.add(len(facts.records))
    return facts


_ID = re.compile(r"\bINV-\d+\b", re.IGNORECASE)
_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DATE = re.compile(
    r"\b(?:(?P<iso>\d{4}-\d{1,2}-\d{1,2})|(?P<dmy>\d{1,2}[-/]\d{1,2}[-/]\d{4})|"
    rf"(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?[ -](?P<m1>{_MONTH})\.?,?[ -](?P<y1>\d{{4}})|"
    rf"(?P<m2>{_MONTH})\.? (?P<d2>\d{{1,2}})(?:st|nd|rd|th)?,? (?P<y2>\d{{4}}))\b",
    re.IGNORECASE,
)
_CURRENCY = r"(?:₹|\$|€|£|\bINR\b|\bUSD\b|\bEUR\b|\bGBP\b|\bRs\.?)"
_CURRENCY_CODES = {"₹": "INR", "rs": "INR", "rs.": "INR", "$": "USD", "€": "EUR", "£": "GBP"}
_NUMBER = re.compile(
    rf"(?<![\w.,-])(?P<before>{_CURRENCY}\s*)?(?P<number>\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"(?P<multiplier>\s*(?:k|lakhs?|crores?|million|thousand)\b)?(?P<after>\s*{_CURRENCY})?(?![\w-]|[.,]\d)",
    re.IGNORECASE,
)
_MULTIPLIERS = {"k": 1_000, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
                "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000}

# Words that name a money field, either before the number or directly after it.
_LABELS_BEFORE = {
    "outstanding_amount": r"outstanding(?: balance| amount)?|balance(?: due| outstanding| remaining)?|"
                          r"remaining(?: balance| amount)?|amount (?:due|outstanding|owed|remaining)|owes?|owing",
    "total_paid": r"(?:total |amount )?paid(?: amount| so far| to date)?|payment amount|payments?(?: of| received| made)",
    "total_amount": r"invoice(?: amount| total| value)|total(?: amount| invoiced| billed| value)?|"
                    r"original amount|billed(?: amount)?|amount",
}
_CONNECTOR = r"(?: (?:on|for|of)(?: invoice)?)?\s*(?:is|was|are|of|:|=|-|stands at|amounts to)?[\s(]*$"
_LABELS_AFTER = {
    "outstanding_amount": r"(?:is |remains |still |currently )*(?:outstanding|remaining|due\b(?! date)|owed|unpaid)",
    "total_paid": r"(?:has been |have been |was |already )*(?:paid|received)",
    "total_amount": r"(?:in )?(?:total|invoiced|billed)\b",
}
_COUNT = re.compile(
    r"\b(\d[\d,]*)\s+(?:(?:overdue|unpaid|paid|partially|partial|eligible|outstanding|total|matching|open|disputed)\s+){0,3}invoices\b",
    re.IGNORECASE,
)
_OVERDUE_DAYS = re.compile(
    r"(?:days? overdue|overdue days|overdue(?: by| for)?)\s*:?\s*(\d+)\b(?![.,]\d|\s*invoices?)|"
    r"\b(\d+)\s+days?\s+(?:over ?due|past (?:the )?due|late)", re.IGNORECASE,
)
_STATUS_WORDS = r"(fully paid|paid in full|partially paid|partly paid|unpaid|partial|paid)"
_STATUS = re.compile(
    rf"(?:status\s*(?:is\s*)?[:\-]?\s*|\b(?:is|remains|marked(?: as)?)\s+(?:now |currently |still |already )?)"
    rf"{_STATUS_WORDS}\b|\b(fully paid|paid in full|partially paid|partly paid|unpaid)\b",
    re.IGNORECASE,
)
_STATUS_CODES = {"fully paid": "paid", "paid in full": "paid", "paid": "paid",
                 "partially paid": "partial", "partly paid": "partial", "partial": "partial", "unpaid": "unpaid"}
_NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bif|\bwhether)\b[\w ]{0,12}$", re.IGNORECASE)


def _normalize(text: str) -> str:
    """Undo typography that would hide a value: unusual dashes and spaces, Markdown emphasis."""
    # "80 100" written with a no-break or thin space is one number. An ordinary space is not joined.
    text = re.sub("(?<=\\d)[\u00a0\u2007\u2009\u202f](?=\\d{3}(?!\\d))", "", text)
    text = re.sub(r"[‐-―−]", "-", text)
    text = re.sub(r"[    ]", " ", text)
    return re.sub(r"\*+|__|`", "", text)


def _segments(reply: str):
    """Yield one text per line; Markdown table rows become 'Header: cell' pieces."""
    headers: list[str] = []
    lines = _normalize(reply).split("\n")
    for index, line in enumerate(lines):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.strip().startswith("|"):
            if set(line) <= set("|-: "):
                continue
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            if following.startswith("|") and set(following) <= set("|-: "):
                headers = [re.sub(r"\([^)]*\)", "", cell).strip() for cell in cells]
                continue
            row_ids = [found.upper() for found in _ID.findall(line)]
            for header, cell in zip(headers or [""] * len(cells), cells):
                yield f"{header}: {cell}" if header else cell, row_ids
        else:
            headers = []
            yield re.sub(r"^\s*(?:[-+•]|\d+[.)])\s+", "", line), None


def _field_of(before: str, after: str) -> str | None:
    matches = []
    for name, words in _LABELS_BEFORE.items():
        found = re.search(rf"\b(?:{words}){_CONNECTOR}", before, re.IGNORECASE)
        if found:
            matches.append((found.start(), name))
    if matches:
        return min(matches)[1]  # The longest label ending at the number.
    for name, words in _LABELS_AFTER.items():
        if re.match(rf"\s*{words}", after, re.IGNORECASE):
            return name
    return None


def _allowed_amounts(facts: Facts, ids: list[str], name: str | None, include_totals: bool) -> set:
    records = [facts.records[key] for key in ids if key in facts.records] if ids else list(facts.records.values())
    names = (name,) if name else MONEY_FIELDS
    allowed = {_money(record[item]) for record in records for item in names if item in record}
    if name in (None, "total_paid"):
        allowed.update(amount for record in records for amount in record["payments"])
    if include_totals:
        allowed.update(amount for item in names for amount in facts.totals.get(item, ()))
    return allowed


def find_unsupported_facts(reply: str, facts: Facts) -> list[str]:
    """Return a description of every statement the tool results do not support."""
    problems: list[str] = []
    carried: list[str] = []
    for text, row_ids in _segments(reply):
        line_ids = row_ids if row_ids else [found.upper() for found in _ID.findall(text)]
        for invoice_id in line_ids:
            if invoice_id not in facts.records and invoice_id not in facts.known_ids:
                problems.append(f"unknown invoice {invoice_id}")
        ids = line_ids or carried
        if row_ids is None and line_ids:
            carried = line_ids if len(set(line_ids)) == 1 else []

        def nearest(position: int) -> list[str]:
            preceding = [found.group(0).upper() for found in _ID.finditer(text) if found.start() < position]
            return preceding[-1:] or ids

        # Dates first: each one must be real data, and a due date must be that invoice's due date.
        for found in _DATE.finditer(text):
            try:
                if found["iso"]:
                    value = datetime.strptime(found["iso"], "%Y-%m-%d").date()
                elif found["dmy"]:
                    value = datetime.strptime(found["dmy"].replace("/", "-"), "%d-%m-%Y").date()
                else:
                    day, month, year = (found["d1"], found["m1"], found["y1"]) if found["d1"] else \
                        (found["d2"], found["m2"], found["y2"])
                    number = next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(month.lower()[:3]))
                    value = date(int(year), number, int(day))
            except (ValueError, StopIteration):
                problems.append(f"invalid date {found.group(0)}")
                continue
            allowed = facts.dates
            if re.search(r"\bdue(?: date)?(?: is| was| on)?\s*:?\s*$", text[:found.start()], re.IGNORECASE):
                records = [facts.records[key] for key in nearest(found.start()) if key in facts.records] \
                    or list(facts.records.values())
                allowed = {_parse_date(record["due_date"]) for record in records if "due_date" in record}
            if value not in allowed:
                problems.append(f"unsupported date {found.group(0)}")

        # Blank out IDs and dates so their digits are not read as amounts.
        plain = re.sub(r"\b[A-Z]+-\d+\b", lambda m: " " * len(m.group(0)), text, flags=re.IGNORECASE)
        plain = _DATE.sub(lambda m: " " * len(m.group(0)), plain)

        for found in _COUNT.finditer(plain):
            if int(found.group(1).replace(",", "")) not in facts.counts:
                problems.append(f"unsupported invoice count {found.group(1)}")
        counted = [found.span(1) for found in _COUNT.finditer(plain)]

        for found in _OVERDUE_DAYS.finditer(plain):
            days = int(found.group(1) or found.group(2))
            keys = nearest(found.start()) or list(facts.records)
            if days not in {facts.records[key].get("overdue_days") for key in keys if key in facts.records}:
                problems.append(f"unsupported overdue period of {days} days")
            counted.append(found.span(1 if found.group(1) else 2))

        for found in _NUMBER.finditer(plain):
            if found.span("number") in counted:
                continue
            before, after = plain[:found.start()], plain[found.end():]
            marker = (found["before"] or found["after"] or "").strip()
            number, multiplier = found["number"], (found["multiplier"] or "").strip().lower()
            if after.lstrip().startswith("%"):
                problems.append(f"calculated percentage {number}%")
                continue
            if re.match(r"\s*(?:days?|invoices?|payments?|pages?|records?|customers?|results?|matches|months?|weeks?|years?)\b",
                        after, re.IGNORECASE) and not marker:
                continue
            name = _field_of(before, after)
            whole = number.replace(",", "")
            looks_like_money = bool(
                marker or multiplier or name or "," in number or re.fullmatch(r"\d+\.\d\d", number)
                or (float(whole) >= 1000 and not 1900 <= float(whole) <= 2100)
            )
            # An unmarked whole number matching a returned count is a count: "20 of 9,405", "Paid: 35".
            # A money label overrides that, except for small ungrouped numbers in a summary breakdown.
            is_count = not marker and not multiplier and "." not in number and int(whole) in facts.counts \
                and (name is None or (bool(facts.totals) and number.isdigit()))
            if not looks_like_money or is_count:
                continue
            if marker and _CURRENCY_CODES.get(marker.lower(), marker.upper()) not in facts.currencies:
                problems.append(f"unsupported currency {marker}")
            amount = Decimal(whole) * _MULTIPLIERS.get(multiplier, 1)
            context = nearest(found.start())
            # Portfolio totals are only valid on lines that do not name a particular invoice.
            if amount not in _allowed_amounts(facts, context, name, include_totals=not line_ids):
                problems.append(f"unsupported {name or 'amount'} {number}")

        if ids or len(facts.records) == 1:
            for found in _STATUS.finditer(plain):
                word = (found.group(1) or found.group(2)).lower()
                # Skip negations and group descriptions such as "partially paid invoices".
                if _NEGATED.search(plain[:found.start()]) or re.match(r"\s*(?:invoices|:\s*\d)", plain[found.end():]):
                    continue
                keys = nearest(found.start()) or list(facts.records)
                statuses = {facts.records[key].get("payment_status") for key in keys if key in facts.records}
                if _STATUS_CODES[word] not in statuses:
                    problems.append(f"unsupported payment status '{word}'")
    return problems


def _summary_lines(tool: str | None, arguments: dict, result: dict) -> list[str]:
    """Counts and per-currency totals exactly as one tool call returned them."""
    if "status_counts" not in result:
        return []
    label = "Overdue invoices" if tool == "get_overdue_invoices" else "Matching invoices"
    filters = [redact_sensitive(str(arguments[key]))[:100] for key in ("customer", "payment_status") if arguments.get(key)]
    if filters:
        label += f" ({', '.join(filters)})"
    counts = result["status_counts"]
    lines = [f"- {label}: {result['count']} (paid: {counts['paid']}, partially paid: {counts['partial']}, "
             f"unpaid: {counts['unpaid']})."]
    for currency, totals in result.get("totals_by_currency", {}).items():
        lines.append(f"- {label}, {currency} totals: invoiced {currency} {totals['total_amount']}, "
                     f"paid {currency} {totals['total_paid']}, outstanding {currency} {totals['outstanding_amount']}.")
    return lines


def verified_summary(reply: str, facts: Facts, results: list | None = None, limit: int = 10) -> str:
    """A safe replacement built only from what was retrieved for this request.

    results is a list of (tool name, arguments, result) for this request's tool calls.
    facts also holds earlier turns and invoices the reply itself named; those are only
    listed when the user named them now. Without results, facts is the request's evidence.
    """
    lines = ["I couldn't verify part of the generated answer against the invoice records, so I've withheld it."]
    current = facts if results is None else collect_facts([result for _, _, result in results])
    records = dict(current.records)
    for key in sorted(facts.known_ids):
        if key in facts.records:
            records.setdefault(key, facts.records[key])
    named = [found.upper() for found in _ID.findall(_normalize(reply))]
    keys = [key for key in dict.fromkeys(named) if key in records] or list(records)
    for key in keys[:limit]:
        record = records[key]
        if "outstanding_amount" not in record:
            continue
        currency = record.get("currency", "")
        lines.append(
            f"- {key} ({record.get('customer_name', 'unknown customer')}): "
            f"invoice amount {currency} {record['total_amount']}, paid {currency} {record['total_paid']}, "
            f"outstanding {currency} {record['outstanding_amount']}, due {record.get('due_date')} (DD-MM-YYYY), "
            f"status {record.get('payment_status')}."
        )
    lines.extend(dict.fromkeys(line for call in results or [] for line in _summary_lines(*call)))
    if len(lines) == 1:
        lines.append("Please ask again, naming the invoice ID.")
    else:
        lines.insert(1, "These are the values in the records:")
    return "\n".join(lines)
