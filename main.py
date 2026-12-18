"""Local web integration: uv run uvicorn main:app --reload."""

from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Literal

from agno.run.base import RunStatus
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.guardrails import run_guarded
from agents.invoice_agent import create_invoice_agent, friendly_error
from database.db import PROJECT_ROOT, initialize_database
from observability.tracing import flush_tracing, setup_tracing
from tools.invoice_tools import get_invoice_page, get_invoices, get_overdue_invoices, get_payment_status
from web_sessions import SessionBusyError, SessionStore

COOKIE_NAME = "invoice_chat"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str


class DashboardResponse(BaseModel):
    as_of: str
    total_invoices: int
    paid_invoices: int
    partial_invoices: int
    unpaid_invoices: int
    total_outstanding: dict[str, str]
    overdue_invoice_count: int
    overdue_outstanding: dict[str, str]
    reminder_eligible_invoice_count: int


class InvoiceRow(BaseModel):
    invoice_id: str
    customer_id: str
    customer_name: str
    currency: str
    total_amount: str
    due_date: str
    total_paid: str
    outstanding_amount: str
    payment_status: Literal["paid", "partial", "unpaid"]
    overdue_days: int
    dispute_status: str
    reminder_eligible: bool


class InvoicePage(BaseModel):
    as_of: str
    items: list[InvoiceRow]
    total: int
    page: int
    page_size: int
    total_pages: int


@asynccontextmanager
async def lifespan(application: FastAPI):
    # No agent is created here, so browsing never loads LLM configuration.
    setup_tracing()  # Does nothing unless LANGSMITH_TRACING=true.
    initialize_database()
    application.state.sessions = SessionStore()
    yield
    application.state.sessions.sessions.clear()
    flush_tracing()


app = FastAPI(title="AI Invoice & Payment Recovery Agent", version="0.2.0", lifespan=lifespan)
app.state.agent_factory = create_invoice_agent
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
templates = Jinja2Templates(directory=PROJECT_ROOT / "templates")


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.middleware("http")
async def browser_safety(request: Request, call_next):
    # Same-origin requests only; local API clients without Origin remain supported.
    origin = request.headers.get("origin")
    if request.method in {"POST", "DELETE"} and origin and origin != str(request.base_url).rstrip("/"):
        return error_response(403, "invalid_origin", "Use the assistant from this application's own page.")
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exception: RequestValidationError):
    # Default validation reports can echo input. Return a bounded, safe message.
    message = ("Messages must contain 1–2,000 characters and no extra fields."
               if request.url.path == "/api/chat" else
               "Check the query parameters: use a valid date, status, page, and page size from 1 to 50.")
    return error_response(422, "invalid_request", message)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/dashboard", response_model=DashboardResponse)
def dashboard(as_of: date | None = None):
    try:
        summary = get_invoices(summary_only=True, as_of=as_of.isoformat() if as_of else None)
        overdue = get_overdue_invoices(summary_only=True, as_of=summary["as_of"])
        return {
            "as_of": summary["as_of"], "total_invoices": summary["count"],
            "paid_invoices": summary["status_counts"]["paid"],
            "partial_invoices": summary["status_counts"]["partial"],
            "unpaid_invoices": summary["status_counts"]["unpaid"],
            "total_outstanding": {currency: values["outstanding_amount"]
                                  for currency, values in summary["totals_by_currency"].items()},
            "overdue_invoice_count": overdue["count"],
            "overdue_outstanding": {currency: values["outstanding_amount"]
                                    for currency, values in overdue["totals_by_currency"].items()},
            "reminder_eligible_invoice_count": summary["reminder_eligible_count"],
        }
    except Exception:
        return error_response(503, "database_unavailable", "Invoice data is unavailable. Please try again.")


@app.get("/api/invoices", response_model=InvoicePage)
def invoices(
    page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=50),
    search: str = Query("", max_length=100), customer: str | None = Query(None, max_length=100),
    payment_status: Literal["paid", "partial", "unpaid"] | None = None,
    overdue_only: bool = False, reminder_eligible: bool | None = None, as_of: date | None = None,
):
    try:
        result = get_invoice_page(customer=customer, payment_status=payment_status, search=search,
                                  reminder_eligible=reminder_eligible, overdue_only=overdue_only,
                                  as_of=as_of.isoformat() if as_of else None, page=page, page_size=page_size)
        return {"as_of": result["as_of"], "items": result["invoices"], "total": result["count"],
                "page": page, "page_size": page_size, "total_pages": result["total_pages"]}
    except Exception:
        return error_response(503, "database_unavailable", "Invoice data is unavailable. Please try again.")


@app.get("/api/invoices/{invoice_id}", response_model=dict[str, Any])
def invoice_detail(invoice_id: str, as_of: date | None = None):
    try:
        result = get_payment_status(invoice_id, as_of=as_of.isoformat() if as_of else None)
        if not result["found"]:
            return error_response(404, "invoice_not_found", "That invoice could not be found.")
        return result
    except Exception:
        return error_response(503, "database_unavailable", "Invoice data is unavailable. Please try again.")


def chat_error(error: Exception | str | None) -> JSONResponse:
    message = friendly_error(error)
    limited = "rate limit" in message.lower()
    return error_response(429 if limited else 503, "rate_limited" if limited else "agent_unavailable", message)


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    store = request.app.state.sessions
    try:
        token, session = store.acquire(request.cookies.get(COOKIE_NAME))
    except SessionBusyError:
        return error_response(409, "session_busy", "A reply is already being prepared. Please wait and try again.")
    try:
        if session.agent is None:
            # This is the existing Phase 1 factory, with its four tools and token settings.
            session.agent = request.app.state.agent_factory()
        result = run_guarded(session.agent, body.message)
        if result.status == RunStatus.error:
            response = chat_error(result.content)
        elif result.status != RunStatus.completed or not isinstance(result.content, str) or not result.content.strip():
            response = error_response(503, "empty_reply", "No complete reply was returned. Please try again.")
        else:
            response = JSONResponse({"reply": result.content})
    except Exception as error:
        response = chat_error(error)
    finally:
        store.release(session)
    response.set_cookie(COOKIE_NAME, token, max_age=store.ttl_seconds, httponly=True,
                        samesite="strict", secure=request.url.scheme == "https", path="/api/chat")
    return response


@app.delete("/api/chat")
def reset_chat(request: Request):
    try:
        request.app.state.sessions.reset(request.cookies.get(COOKIE_NAME))
    except SessionBusyError:
        return error_response(409, "session_busy", "Wait for the current reply before starting a new conversation.")
    response = JSONResponse({"status": "reset"})
    response.delete_cookie(COOKIE_NAME, path="/api/chat")
    return response
