"use strict";

const $ = (id) => document.getElementById(id);
const state = { page: 1, totalPages: 0, invoiceController: null, searchTimer: null, chatBusy: false, dashboardBusy: false, detailController: null };
const statusLabels = { paid: "Fully paid", partial: "Partially paid", unpaid: "Unpaid" };

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function appendMarkdownInline(target, text) {
  // Only these Markdown markers create elements. HTML, URLs, and attributes
  // from the response are always literal text, never parsed or executed.
  const markers = /(\*\*([^*\n]+)\*\*|__([^_\n]+)__|`([^`\n]+)`|\*([^*\n]+)\*)/g;
  let position = 0;
  for (const match of text.matchAll(markers)) {
    target.append(document.createTextNode(text.slice(position, match.index)));
    const tag = match[2] || match[3] ? "strong" : match[4] ? "code" : "em";
    target.append(node(tag, "", match[2] || match[3] || match[4] || match[5]));
    position = match.index + match[0].length;
  }
  target.append(document.createTextNode(text.slice(position)));
}

function markdownCells(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((value) => value.trim());
}

function renderMarkdown(text) {
  const fragment = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  let paragraph = null;
  let list = null;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    if (!line.trim()) { paragraph = list = null; continue; }
    if (/^\s*```/.test(line)) {
      const code = [];
      while (index + 1 < lines.length && !/^\s*```/.test(lines[index + 1])) code.push(lines[++index]);
      if (index + 1 < lines.length) index += 1;
      const pre = node("pre"); pre.append(node("code", "", code.join("\n"))); fragment.append(pre);
      paragraph = list = null; continue;
    }
    const delimiter = index + 1 < lines.length ? markdownCells(lines[index + 1]) : [];
    if (line.includes("|") && delimiter.length > 1 && delimiter.every((value) => /^:?-{3,}:?$/.test(value))) {
      const wrapper = node("div", "markdown-table-scroll");
      wrapper.setAttribute("tabindex", "0"); wrapper.setAttribute("role", "region");
      wrapper.setAttribute("aria-label", "Assistant response table");
      const table = node("table"); const head = node("thead"); const header = node("tr");
      markdownCells(line).forEach((value) => {
        const th = node("th"); th.setAttribute("scope", "col"); appendMarkdownInline(th, value); header.append(th);
      });
      head.append(header); const body = node("tbody"); index += 1;
      while (index + 1 < lines.length && lines[index + 1].trim() && lines[index + 1].includes("|")) {
        const row = node("tr");
        markdownCells(lines[++index]).forEach((value) => { const td = node("td"); appendMarkdownInline(td, value); row.append(td); });
        body.append(row);
      }
      table.append(head, body); wrapper.append(table); fragment.append(wrapper);
      paragraph = list = null; continue;
    }
    const item = line.match(/^\s*(?:([-+*])|\d+[.)])\s+(.+)$/);
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (!list || list.tagName.toLowerCase() !== tag) { list = node(tag); fragment.append(list); }
      const li = node("li"); appendMarkdownInline(li, item[2]); list.append(li); paragraph = null; continue;
    }
    list = null;
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    if (heading) {
      const title = node("h3"); appendMarkdownInline(title, heading[1]); fragment.append(title); paragraph = null; continue;
    }
    if (!paragraph) { paragraph = node("p"); fragment.append(paragraph); }
    else paragraph.append(node("br"));  // Retain reminder/address line breaks.
    appendMarkdownInline(paragraph, line);
  }
  return fragment;
}

async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, { credentials: "same-origin", ...options }); }
  catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("We couldn’t reach the server. Check your connection and try again.");
  }
  let data;
  try { data = await response.json(); }
  catch { throw new Error("The server returned an unexpected response. Please try again."); }
  if (!response.ok) throw new Error(data.error?.message || "Something went wrong. Please try again.");
  return data;
}

function money(amount, currency = "INR") {
  // Formatting only: balances and all financial calculations come from Python.
  try { return new Intl.NumberFormat("en-IN", { style: "currency", currency, minimumFractionDigits: 2 }).format(amount); }
  catch { return `${currency} ${amount}`; }
}

function showAmounts(target, values) {
  target.replaceChildren();
  const entries = Object.entries(values);
  if (!entries.length) target.textContent = "—";
  entries.forEach(([currency, amount]) => target.append(node("span", "currency-line", money(amount, currency))));
}

function dateLabel(value, sourceFormat = false) {
  const parts = value.split("-").map(Number);
  const [year, month, day] = sourceFormat ? [parts[2], parts[1], parts[0]] : parts;
  return new Date(year, month - 1, day).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

function message(target, text, isError = false, retry = null) {
  target.replaceChildren();
  target.classList.toggle("error", isError);
  if (text) target.append(node("span", "", text));
  if (retry) {
    const button = node("button", "text-button", "Try again");
    button.type = "button";
    button.addEventListener("click", retry);
    target.append(button);
  }
}

function navigate(view) {
  const selected = ["dashboard", "invoices", "assistant"].includes(view) ? view : "dashboard";
  document.querySelectorAll(".view").forEach((section) => { section.hidden = section.id !== `${selected}-view`; });
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.dataset.view === selected;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  });
  if (selected === "invoices") loadInvoices();
}

function selectInvoices(attention) {
  clearTimeout(state.searchTimer);
  $("invoice-search").value = "";
  $("status-filter").value = "";
  $("attention-filter").value = attention;
  state.page = 1;
  if (location.hash === "#invoices") loadInvoices(); else location.hash = "invoices";
}

function eligibility(row) {
  if (row.reminder_eligible) return node("span", "tag tag-eligible", "Eligible");
  if (row.dispute_status === "open") return node("span", "tag tag-blocked", "Dispute open");
  return node("span", "not-eligible", "Not eligible");
}

function invoiceButton(row) {
  const button = node("button", "invoice-link", row.invoice_id);
  button.type = "button";
  button.setAttribute("aria-label", `View ${row.invoice_id} payment details`);
  button.addEventListener("click", () => showInvoice(row.invoice_id));
  return button;
}

function cell(content, className = "") {
  const element = node("td", className);
  element.append(content instanceof Node ? content : document.createTextNode(String(content)));
  return element;
}

function invoiceRow(row, preview = false) {
  const tr = node("tr");
  tr.append(cell(invoiceButton(row)));
  const customer = cell(row.customer_name);
  if (row.dispute_status === "open") customer.append(node("span", "subtext dispute-note", "Open dispute"));
  tr.append(customer);
  if (!preview) tr.append(cell(money(row.total_amount, row.currency), "numeric"), cell(money(row.total_paid, row.currency), "numeric"));
  tr.append(cell(money(row.outstanding_amount, row.currency), "numeric"));
  if (preview) tr.append(cell(`${row.overdue_days} days`));
  else {
    tr.append(cell(node("span", `tag tag-${row.payment_status}`, statusLabels[row.payment_status])));
    const due = cell(dateLabel(row.due_date, true));
    if (row.overdue_days > 0) due.append(node("span", "subtext", `${row.overdue_days} days overdue`));
    tr.append(due);
  }
  tr.append(cell(eligibility(row)));
  return tr;
}

async function loadDashboard() {
  if (state.dashboardBusy) return;
  state.dashboardBusy = true;
  $("refresh-dashboard").disabled = true;
  message($("dashboard-message"), "Loading your dashboard…");
  $("dashboard-content").hidden = true;
  try {
    const data = await api("/api/dashboard");
    $("dashboard-date").textContent = `As of ${dateLabel(data.as_of)}`;
    $("total-invoices").textContent = data.total_invoices;
    $("portfolio-count").textContent = data.total_invoices;
    $("overdue-count").textContent = data.overdue_invoice_count;
    $("eligible-count").textContent = data.reminder_eligible_invoice_count;
    $("focus-eligible").textContent = data.reminder_eligible_invoice_count;
    showAmounts($("total-outstanding"), data.total_outstanding);
    showAmounts($("overdue-outstanding"), data.overdue_outstanding);
    let offset = 0;
    const circumference = 2 * Math.PI * 62;
    [["paid", data.paid_invoices], ["partial", data.partial_invoices], ["unpaid", data.unpaid_invoices]].forEach(([status, count]) => {
      $(status + "-count").textContent = count;
      const length = data.total_invoices ? count / data.total_invoices * circumference : 0;
      $("donut-" + status).setAttribute("stroke-dasharray", `${length} ${circumference - length}`);
      $("donut-" + status).setAttribute("stroke-dashoffset", -offset);
      offset += length;
    });
    message($("dashboard-message"), "");
    $("dashboard-content").hidden = false;
    await loadPreview(data.as_of);
  } catch (error) {
    $("dashboard-date").textContent = "Data unavailable";
    message($("dashboard-message"), error.message, true, loadDashboard);
  } finally {
    state.dashboardBusy = false;
    $("refresh-dashboard").disabled = false;
  }
}

async function loadPreview(asOf) {
  $("preview-body").replaceChildren();
  message($("preview-message"), "Loading overdue invoices…");
  try {
    const data = await api(`/api/invoices?overdue_only=true&page_size=5&as_of=${encodeURIComponent(asOf)}`);
    data.items.forEach((row) => $("preview-body").append(invoiceRow(row, true)));
    message($("preview-message"), data.items.length ? "" : "No overdue invoices. You’re all caught up.");
  } catch (error) { message($("preview-message"), error.message, true, () => loadPreview(asOf)); }
}

async function loadInvoices() {
  state.invoiceController?.abort();
  const controller = new AbortController();
  state.invoiceController = controller;
  const params = new URLSearchParams({ page: String(state.page), page_size: "10" });
  if ($("invoice-search").value.trim()) params.set("search", $("invoice-search").value.trim());
  if ($("status-filter").value) params.set("payment_status", $("status-filter").value);
  if ($("attention-filter").value === "overdue") params.set("overdue_only", "true");
  if ($("attention-filter").value === "eligible") params.set("reminder_eligible", "true");
  $("invoice-body").replaceChildren();
  $("previous-page").disabled = $("next-page").disabled = true;
  $("page-info").textContent = "Loading invoices…";
  $("page-number").textContent = "";
  message($("invoice-message"), "Loading invoice records…");
  try {
    const data = await api(`/api/invoices?${params}`, { signal: controller.signal });
    if (controller.signal.aborted) return;
    state.totalPages = data.total_pages;
    $("invoice-date").textContent = `As of ${dateLabel(data.as_of)}`;
    data.items.forEach((row) => $("invoice-body").append(invoiceRow(row)));
    message($("invoice-message"), data.items.length ? "" : "No invoices match these filters. Try another search or clear the filters.");
    const start = data.total ? (data.page - 1) * data.page_size + 1 : 0;
    const end = data.total ? start + data.items.length - 1 : 0;
    $("page-info").textContent = `Showing ${start}–${end} of ${data.total} invoices`;
    $("page-number").textContent = data.total_pages ? `Page ${data.page} of ${data.total_pages}` : "";
    $("previous-page").disabled = data.page <= 1;
    $("next-page").disabled = data.page >= data.total_pages;
  } catch (error) {
    if (error.name === "AbortError") return;
    $("page-info").textContent = "Invoice data unavailable";
    message($("invoice-message"), error.message, true, loadInvoices);
  }
}

async function showInvoice(invoiceId) {
  state.detailController?.abort();
  const controller = new AbortController();
  state.detailController = controller;
  $("detail-title").textContent = invoiceId;
  $("detail-content").replaceChildren(node("p", "muted", "Loading invoice details…"));
  if (!$("invoice-dialog").open) $("invoice-dialog").showModal();
  try {
    const data = await api(`/api/invoices/${encodeURIComponent(invoiceId)}`, { signal: controller.signal });
    if (controller.signal.aborted) return;
    const content = $("detail-content");
    content.replaceChildren(node("p", "detail-customer", data.customer_name), node("p", "detail-meta", `Due ${dateLabel(data.due_date, true)} · ${statusLabels[data.payment_status]} · As of ${dateLabel(data.as_of)}`));
    const amounts = node("dl", "detail-balances");
    [["Invoice amount", data.total_amount], ["Paid amount", data.total_paid], ["Outstanding", data.outstanding_amount]].forEach(([label, amount]) => {
      const group = node("div"); group.append(node("dt", "", label), node("dd", "", money(amount, data.currency))); amounts.append(group);
    });
    content.append(amounts, eligibility(data));
    if (!data.reminder_eligible) content.append(node("p", "detail-reasons", data.reminder_reasons.join(" ")));
    const payments = node("section", "payment-list");
    payments.append(node("h3", "", "Recorded payments"));
    if (!data.payments.length) payments.append(node("p", "muted", "No payments have been recorded for this invoice."));
    else {
      const scroll = node("div", "table-scroll"); const table = node("table", "data-table");
      const caption = node("caption", "sr-only", "Payment transactions");
      const head = node("thead"); const header = node("tr");
      ["Payment ID", "Payment date", "Amount"].forEach((label) => header.append(node("th", "", label)));
      head.append(header); const body = node("tbody");
      data.payments.forEach((payment) => { const row = node("tr"); row.append(cell(payment.payment_id), cell(dateLabel(payment.payment_date, true)), cell(money(payment.paid_amount, payment.currency))); body.append(row); });
      table.append(caption, head, body); scroll.append(table); payments.append(scroll);
    }
    const actions = node("div", "detail-actions");
    [["Ask about this invoice", `What is the payment status of ${data.invoice_id}?`], ["Draft with assistant", `Draft a payment reminder for ${data.invoice_id}.`]].forEach(([label, question], index) => {
      const button = node("button", index ? "button button-primary" : "button button-secondary", label);
      button.type = "button"; button.disabled = Boolean(index && !data.reminder_eligible);
      button.addEventListener("click", () => { $("invoice-dialog").close(); prepareQuestion(question); });
      actions.append(button);
    });
    content.append(payments, actions, node("p", "detail-note", "Reminder drafts are prepared in the AI Assistant. No emails are sent."));
  } catch (error) {
    if (error.name !== "AbortError") $("detail-content").replaceChildren(node("p", "detail-reasons", error.message));
  }
}

function prepareQuestion(question) {
  if (state.chatBusy) return;
  location.hash = "assistant";
  $("chat-input").value = question;
  updateCounter();
  requestAnimationFrame(() => $("chat-input").focus());
}

function updateCounter() { $("message-counter").textContent = `${$("chat-input").value.length.toLocaleString("en-IN")} / 2,000`; }

function addMessage(text, role, pending = false) {
  $("chat-messages").querySelector(".chat-welcome")?.remove();
  const article = node("div", `chat-message ${role}-message${pending ? " pending-message" : ""}`);
  article.append(node("span", "message-author", role === "user" ? "You" : "Invoice assistant"));
  const body = node("div", "message-body");
  if (pending) { const spinner = node("span", "spinner"); spinner.setAttribute("aria-hidden", "true"); body.append(spinner); }
  if (role === "assistant" && !pending) body.append(renderMarkdown(text));
  else body.append(document.createTextNode(text));
  article.append(body);
  $("chat-messages").append(article);
  $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  return article;
}

async function sendMessage(event) {
  event.preventDefault();
  const text = $("chat-input").value.trim();
  if (!text || state.chatBusy) return;
  state.chatBusy = true;
  $("send-message").disabled = $("new-chat").disabled = $("chat-input").disabled = true;
  addMessage(text, "user");
  $("chat-input").value = ""; updateCounter();
  const pending = addMessage("Checking invoice records…", "assistant", true);
  try {
    const data = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text }) });
    pending.remove(); addMessage(data.reply, "assistant");
  } catch (error) {
    pending.remove();
    const failed = addMessage(error.message, "error");
    const retry = node("button", "text-button retry-button", "Edit and retry");
    retry.type = "button"; retry.addEventListener("click", () => prepareQuestion(text)); failed.append(retry);
  } finally {
    state.chatBusy = false;
    $("send-message").disabled = $("new-chat").disabled = $("chat-input").disabled = false;
    $("chat-input").focus();
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  }
}

// Bind UI events after defining the rendering and application helpers.
window.addEventListener("hashchange", () => { if (location.hash !== "#main") navigate(location.hash.slice(1)); });
$("refresh-dashboard").addEventListener("click", loadDashboard);
$("review-eligible").addEventListener("click", () => selectInvoices("eligible"));
$("view-overdue").addEventListener("click", () => selectInvoices("overdue"));
$("filter-form").addEventListener("submit", (event) => { event.preventDefault(); clearTimeout(state.searchTimer); state.page = 1; loadInvoices(); });
$("invoice-search").addEventListener("input", () => { clearTimeout(state.searchTimer); state.searchTimer = setTimeout(() => { state.page = 1; loadInvoices(); }, 300); });
[$("status-filter"), $("attention-filter")].forEach((element) => element.addEventListener("change", () => { clearTimeout(state.searchTimer); state.page = 1; loadInvoices(); }));
$("clear-filters").addEventListener("click", () => selectInvoices(""));
$("previous-page").addEventListener("click", () => { if (state.page > 1) { state.page -= 1; loadInvoices(); } });
$("next-page").addEventListener("click", () => { if (state.page < state.totalPages) { state.page += 1; loadInvoices(); } });
$("close-dialog").addEventListener("click", () => $("invoice-dialog").close());
$("invoice-dialog").addEventListener("close", () => state.detailController?.abort());
document.querySelectorAll("[data-question]").forEach((button) => button.addEventListener("click", () => prepareQuestion(button.dataset.question)));
$("chat-input").addEventListener("input", updateCounter);
$("chat-input").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("chat-form").requestSubmit(); } });
$("chat-form").addEventListener("submit", sendMessage);
$("new-chat").addEventListener("click", async () => {
  if (state.chatBusy) return;
  state.chatBusy = true;
  $("send-message").disabled = $("new-chat").disabled = $("chat-input").disabled = true;
  try {
    await api("/api/chat", { method: "DELETE" });
    $("chat-messages").replaceChildren();
    addMessage("A fresh conversation is ready. What would you like to check?", "assistant");
    $("chat-input").value = ""; updateCounter(); $("chat-input").focus();
  } catch (error) { addMessage(error.message, "error"); }
  finally {
    state.chatBusy = false;
    $("send-message").disabled = $("new-chat").disabled = $("chat-input").disabled = false;
    $("chat-input").focus();
  }
});
navigate(location.hash.slice(1));
loadDashboard();
