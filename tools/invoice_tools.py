"""Invoice calculations and reminder checks using SQLite and exact decimals."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from database import db
from observability.tracing import traced_tool

ZERO = Decimal("0")


def _reference_date(as_of: str | None) -> date:
    if as_of is None:
        return date.today()
    try:
        return date.fromisoformat(as_of)
    except ValueError:
        raise ValueError("Use an ISO reference date: YYYY-MM-DD.") from None


def _money(amount: Decimal) -> str:
    return format(amount, ".2f")


def _load_statuses(
    as_of: str | None = None, invoice_id: str | None = None, customer: str | None = None,
) -> tuple[date, list[dict[str, Any]]]:
    reference = _reference_date(as_of)
    db.ensure_database()
    clauses, parameters = [], []
    if invoice_id is not None:
        clauses.append("i.invoice_id = ?")
        parameters.append(invoice_id.strip().upper())
    if customer is not None and customer.strip():
        # A substring match without interpreting SQL wildcard characters.
        clauses.append("(instr(lower(i.customer_name), lower(?)) > 0 OR i.customer_id = ?)")
        parameters.extend((customer.strip(), customer.strip().upper()))
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with db.get_connection() as connection:
        rows = db.fetch_all(
            connection, "load_invoice_payments",
            """SELECT i.*, p.payment_id, p.payment_date, p.paid_amount,
                      p.currency AS payment_currency
               FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id"""
            + where + " ORDER BY i.invoice_id, p.payment_id",
            parameters,
        )

    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row["invoice_id"]
        if key not in grouped:
            grouped[key] = {field: row[field] for field in db.INVOICE_FIELDS}
            grouped[key]["payments"] = []
        if row["payment_id"] is not None:
            if row["currency"] != row["payment_currency"]:
                raise ValueError("A payment currency does not match its invoice.")
            grouped[key]["payments"].append({
                "payment_id": row["payment_id"], "invoice_id": key,
                "payment_date": row["payment_date"], "paid_amount": row["paid_amount"],
                "currency": row["payment_currency"],
            })

    for status in grouped.values():
        total = Decimal(status["total_amount"])
        paid = sum((Decimal(p["paid_amount"]) for p in status["payments"]), ZERO)
        balance = max(total - paid, ZERO)
        due = datetime.strptime(status["due_date"], "%d-%m-%Y").date()
        overdue = max((reference - due).days, 0) if balance > ZERO else 0
        has_dispute = status["dispute_status"].strip().lower() == "open"
        # Unknown dispute states are blocked rather than assumed safe to remind.
        reasons = []
        if balance == ZERO:
            reasons.append("The invoice has no outstanding balance.")
        if overdue == 0:
            reasons.append("The invoice is not overdue with an outstanding balance.")
        if status["dispute_status"].strip().lower() != "none":
            reasons.append("The invoice has an open dispute." if has_dispute
                           else "The dispute status needs review.")
        status.update(
            found=True, as_of=reference.isoformat(), total_paid=_money(paid),
            outstanding_amount=_money(balance), credit_amount=_money(max(paid - total, ZERO)),
            payment_status="paid" if balance == ZERO else "partial" if paid > ZERO else "unpaid",
            overdue_days=overdue, is_overdue=overdue > 0, has_open_dispute=has_dispute,
            reminder_eligible=not reasons, reminder_reasons=reasons,
        )
    return reference, list(grouped.values())


def _format_cents(value: int) -> str:
    whole, fraction = divmod(value, 100)
    return f"{whole}.{fraction:02d}"


def _source_filter(customer: str | None, search: str) -> tuple[str, dict[str, Any]]:
    clauses, parameters = [], {}
    if customer is not None and customer.strip():
        clauses.append("(instr(lower(i.customer_name), lower(:customer)) > 0 OR i.customer_id = :customer_id)")
        parameters.update(customer=customer.strip(), customer_id=customer.strip().upper())
    if search.strip():
        clauses.append("(instr(casefold(i.invoice_id), :search) > 0 OR instr(casefold(i.customer_name), :search) > 0)")
        parameters["search"] = search.strip().casefold()
    return " AND ".join(clauses) or "1", parameters


def _ledger_sql(
    reference: date, customer: str | None, search: str, payment_status: str | None,
    reminder_eligible: bool | None, overdue_only: bool, materialized: bool,
) -> tuple[str, dict[str, Any]]:
    """One exact ledger expression shared by summaries, filtered counts, and rows."""
    source_where, parameters = _source_filter(customer, search)
    parameters["reference_ordinal"] = reference.toordinal()
    filters = []
    if payment_status is not None:
        filters.append("payment_status = :payment_status")
        parameters["payment_status"] = payment_status
    if reminder_eligible is not None:
        filters.append("reminder_eligible = :eligible")
        parameters["eligible"] = int(reminder_eligible)
    if overdue_only:
        filters.append("overdue_days > 0")
    selected_where = " AND ".join(filters) or "1"
    # Materialize aggregates once for summaries. For pages, leave the CTE inline
    # so SQLite can apply indexed invoice ordering and LIMIT before projecting rows.
    hint = "MATERIALIZED" if materialized else "NOT MATERIALIZED"
    sql = f"""WITH ledger AS {hint} (
        SELECT i.*, money_cents(i.total_amount) AS total_cents,
            COALESCE((SELECT SUM(money_cents(p.paid_amount)) FROM payments p
                      WHERE p.invoice_id = i.invoice_id), 0) AS paid_cents,
            EXISTS(SELECT 1 FROM payments p WHERE p.invoice_id = i.invoice_id
                   AND p.currency <> i.currency) AS currency_mismatch
        FROM invoices i WHERE {source_where}
    ), balances AS (
        SELECT ledger.*, MAX(total_cents - paid_cents, 0) AS balance_cents FROM ledger
    ), states AS (
        SELECT balances.*,
            CASE WHEN balance_cents = 0 THEN 'paid'
                 WHEN paid_cents > 0 THEN 'partial' ELSE 'unpaid' END AS payment_status,
            CASE WHEN balance_cents > 0 THEN MAX(:reference_ordinal - date_ordinal(due_date), 0)
                 ELSE 0 END AS overdue_days
        FROM balances
    ), eligibility AS (
        SELECT states.*, (balance_cents > 0 AND overdue_days > 0
                          AND lower(trim(dispute_status)) = 'none') AS reminder_eligible
        FROM states
    ), selected AS (SELECT * FROM eligibility WHERE {selected_where}) """
    return sql, parameters


def _sql_summary(connection, sql: str, parameters: dict, reference: date) -> dict[str, Any]:
    rows = db.fetch_all(connection, "summarize_ledger", sql + """
        SELECT currency, COUNT(*) AS invoice_count,
            SUM(payment_status = 'paid') AS paid_count,
            SUM(payment_status = 'partial') AS partial_count,
            SUM(payment_status = 'unpaid') AS unpaid_count,
            SUM(reminder_eligible) AS eligible_count,
            SUM(total_cents) AS total_amount, SUM(paid_cents) AS total_paid,
            SUM(balance_cents) AS outstanding_amount, MAX(currency_mismatch) AS mismatch
        FROM selected GROUP BY currency ORDER BY currency""", parameters)
    if any(row["mismatch"] for row in rows):
        raise ValueError("A payment currency does not match its invoice.")
    return {
        "as_of": reference.isoformat(), "count": sum(row["invoice_count"] for row in rows),
        "status_counts": {status: sum(row[status + "_count"] for row in rows) for status in ("paid", "partial", "unpaid")},
        "reminder_eligible_count": sum(row["eligible_count"] for row in rows),
        "totals_by_currency": {row["currency"]: {
            field: _format_cents(row[field]) for field in ("total_amount", "total_paid", "outstanding_amount")
        } for row in rows},
    }


def _invoice_row(row) -> dict[str, Any]:
    if row["currency_mismatch"]:
        raise ValueError("A payment currency does not match its invoice.")
    return {
        "invoice_id": row["invoice_id"], "customer_id": row["customer_id"], "customer_name": row["customer_name"],
        "currency": row["currency"], "total_amount": row["total_amount"], "due_date": row["due_date"],
        "total_paid": _format_cents(row["paid_cents"]), "outstanding_amount": _format_cents(row["balance_cents"]),
        "payment_status": row["payment_status"], "overdue_days": row["overdue_days"],
        "dispute_status": row["dispute_status"], "reminder_eligible": bool(row["reminder_eligible"]),
    }


def _query_collection(
    *, customer=None, payment_status=None, reminder_eligible=None, summary_only=False, as_of=None,
    search="", overdue_only=False, page=None, page_size=50, include_summary=True,
) -> dict[str, Any]:
    reference = _reference_date(as_of)
    if page is not None and (page < 1 or not 1 <= page_size <= 50):
        raise ValueError("Use page >= 1 and page_size between 1 and 50.")
    db.ensure_database()
    arguments = (reference, customer, search, payment_status, reminder_eligible, overdue_only)
    with db.get_connection() as connection:
        # A short read transaction keeps the count, summary, and page consistent.
        connection.execute("BEGIN")
        sql, parameters = _ledger_sql(*arguments, materialized=True)
        page_rows = None
        if include_summary:
            result = _sql_summary(connection, sql, parameters, reference)
        else:
            filtered = bool(customer and customer.strip()) or bool(search.strip()) or payment_status is not None or reminder_eligible is not None or overdue_only
            if filtered:
                # One filtered scan supplies both count and page. This avoids
                # scanning customer/search matches again in a separate count query.
                values = {**parameters, "limit": page_size, "offset": (page - 1) * page_size}
                page_rows = db.fetch_all(connection, "select_filtered_page", sql + "SELECT *, COUNT(*) OVER() AS match_count FROM selected ORDER BY invoice_id LIMIT :limit OFFSET :offset", values)
                count = page_rows[0]["match_count"] if page_rows else db.fetch_all(connection, "count_filtered", sql + "SELECT COUNT(*) FROM selected", parameters)[0][0]
            else:
                where, values = _source_filter(customer, search)
                count = db.fetch_all(connection, "count_invoices", "SELECT COUNT(*) FROM invoices i WHERE " + where, values)[0][0]
            result = {"as_of": reference.isoformat(), "count": count}
        if not summary_only:
            if page_rows is None:
                sql, parameters = _ledger_sql(*arguments, materialized=False)
                limit = ""
                if page is not None:
                    limit = " LIMIT :limit OFFSET :offset"
                    parameters.update(limit=page_size, offset=(page - 1) * page_size)
                page_rows = db.fetch_all(connection, "select_invoices", sql + "SELECT * FROM selected ORDER BY invoice_id" + limit, parameters)
            result["invoices"] = [_invoice_row(row) for row in page_rows]
            if page is not None:
                total_pages = (result["count"] + page_size - 1) // page_size
                result.update(page=page, page_size=page_size, returned_count=len(result["invoices"]),
                              total_pages=total_pages, has_more=page < total_pages,
                              next_page=page + 1 if page < total_pages else None)
    return result


@traced_tool
def get_invoices(
    customer: str | None = None, payment_status: str | None = None,
    reminder_eligible: bool | None = None, summary_only: bool = False, as_of: str | None = None,
    *, page: int | None = None, page_size: int = 50,
) -> dict[str, Any]:
    """List invoices and exact totals; optionally filter by customer, status, or eligibility.

    Args:
        customer: Customer name substring or customer ID.
        payment_status: One of paid, partial, unpaid; omit for all statuses.
        reminder_eligible: True for eligible invoices, False for ineligible, or omit for all.
        summary_only: True for totals/count questions to avoid returning a long invoice list.
        as_of: Optional YYYY-MM-DD reference date for overdue checks; defaults to today.
        page: Optional page number; omit to retain the existing Python full-list interface.
        page_size: Records per requested page, from 1 to 50.
    """
    if payment_status is not None and payment_status not in {"paid", "partial", "unpaid"}:
        return {"error": "payment_status must be paid, partial, or unpaid."}
    return _query_collection(customer=customer, payment_status=payment_status, reminder_eligible=reminder_eligible,
                             summary_only=summary_only, as_of=as_of, page=page, page_size=page_size)


@traced_tool
def get_invoice_page(
    *, page: int = 1, page_size: int = 10, search: str = "", customer: str | None = None,
    payment_status: str | None = None, overdue_only: bool = False,
    reminder_eligible: bool | None = None, as_of: str | None = None,
) -> dict[str, Any]:
    """API utility: SQL filtering/count/pagination, without unrequested portfolio totals."""
    return _query_collection(customer=customer, payment_status=payment_status, reminder_eligible=reminder_eligible,
                             as_of=as_of, search=search, overdue_only=overdue_only, page=page,
                             page_size=page_size, include_summary=False)


@traced_tool
def get_payment_status(invoice_id: str, as_of: str | None = None) -> dict[str, Any]:
    """Return invoice details, every payment, exact balance, and reminder eligibility.

    Args:
        invoice_id: Invoice identifier, such as INV-009.
        as_of: Optional YYYY-MM-DD reference date for overdue checks; defaults to today.
    """
    reference, statuses = _load_statuses(as_of=as_of, invoice_id=invoice_id)
    if not statuses:
        return {"found": False, "as_of": reference.isoformat(), "error": "Invoice not found."}
    return statuses[0]


@traced_tool
def get_overdue_invoices(
    as_of: str | None = None, summary_only: bool = False, *, page: int | None = None, page_size: int = 50,
    customer: str | None = None,
) -> dict[str, Any]:
    """List overdue invoices with positive balances, including partial payments and disputes.

    Args:
        as_of: Optional YYYY-MM-DD reference date for overdue checks; defaults to today.
        summary_only: True for overdue totals/counts; False returns every matching invoice.
        page: Optional page number; omit to retain the existing Python full-list interface.
        page_size: Records per requested page, from 1 to 50.
        customer: Optional customer name substring or ID. Count and totals still cover every match.
    """
    return _query_collection(as_of=as_of, overdue_only=True, summary_only=summary_only, page=page,
                             page_size=page_size, customer=customer)


@traced_tool
def draft_reminder(invoice_id: str, as_of: str | None = None) -> dict[str, Any]:
    """Validate eligibility and prepare an unsent, polite payment reminder.

    Args:
        invoice_id: Invoice identifier, such as INV-009.
        as_of: Optional YYYY-MM-DD reference date for overdue checks; defaults to today.
    """
    status = get_payment_status(invoice_id, as_of=as_of)
    if not status["found"]:
        return {**status, "eligible": False, "draft": None}
    if not status["reminder_eligible"]:
        return {"eligible": False, "draft": None, "invoice": status,
                "reason": " ".join(status["reminder_reasons"])}
    draft = (
        f"Subject: Payment reminder for invoice {status['invoice_id']}\n\n"
        f"Dear {status['customer_name']},\n\n"
        f"Our records show an outstanding balance of {status['currency']} "
        f"{status['outstanding_amount']} on invoice {status['invoice_id']}, "
        f"which was due on {status['due_date']} (DD-MM-YYYY). "
        "Please arrange payment at your earliest convenience. If you have already "
        "made the payment, please share the payment details so we can reconcile our records.\n\n"
        "Please let us know if you have any questions. Thank you for your attention.\n\n"
        "Kind regards,\nAccounts Receivable"
    )
    return {"eligible": True, "draft": draft, "invoice": status, "sent": False}
