"""Best-effort lead notification: POST each new lead to LEAD_WEBHOOK_URL (Slack, Discord, Zapier, Make, n8n...)."""
from __future__ import annotations

import json
import logging
import threading
import urllib.request

log = logging.getLogger("askudit.notify")
_pending: list[threading.Thread] = []


def _post(url: str, payload: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "ask-udit/1.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        resp.read()


def _safe_post(url: str, payload: dict) -> None:
    try:
        _post(url, payload)
    except Exception as exc:  # the lead is already stored and logged; a webhook outage must not break the chat
        log.warning("lead webhook failed: %s", type(exc).__name__)


def notify_lead(url: str, lead: dict) -> None:
    if not url.startswith("https://"):
        return
    summary = "New Ask Udit lead: " + " | ".join(f"{k}: {v}" for k, v in lead.items() if v)
    # `text` suits Slack-style hooks, `content` Discord, `lead` everything that reads JSON
    t = threading.Thread(target=_safe_post, args=(url, {"text": summary, "content": summary[:1900], "lead": lead}), daemon=True)
    t.start()
    _pending[:] = [x for x in _pending if x.is_alive()] + [t]


def drain(timeout: float = 5.0) -> None:
    """Wait for in-flight notifications (tests, shutdown)."""
    for t in list(_pending):
        t.join(timeout)
