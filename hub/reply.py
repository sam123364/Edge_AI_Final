"""
hub/reply.py -- deterministic factual replies for the homeowner, with optional offline Ollama support.

By default HUB_LM="none", so every decision is answered locally from deterministic,
factual templates with no localhost network call or timeout risk.

To opt in to a local Ollama model offline (https://ollama.com):
    ollama pull qwen2.5:0.5b
    $env:HUB_LM = "qwen2.5:0.5b"
Even when HUB_LM is enabled, DND, held, and urgent events always use deterministic templates,
and the battery clause is always formatted directly from the Assignment 1 model's reading.
"""
import math
import os
import time

import requests

LM = os.environ.get("HUB_LM", "none")
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "2.5"))
CONNECT_TIMEOUT_S = float(os.environ.get("HUB_LM_CONNECT_TIMEOUT", "0.4"))
BACKOFF_S = 60          # after an LM failure or timeout, use templates for this long
_lm_down_until = 0.0    # prevents repeated stalls across subsequent decisions

_DISABLED_LM_VALUES = {"", "none", "0", "false", "no", "off", "template"}
_TEMPLATE_ONLY_KEYS = {"dnd_on", "dnd_off", "dnd", "held", "urgent"}
_TEMPLATE_ONLY_ACTIONS = {"dnd", "urgent"}

TEMPLATES = {
    "visitor": "Someone is at the door ({cause}). Visitor #{visitors} today.",
    "ring": "A visitor asked you to come to the door ({cause}).",
    "message": "A visitor wants to leave a message ({cause}).",
    "cancel": "The visitor cancelled ({cause}); nothing to do.",
    "urgent": "URGENT: a visitor needs you at the door now ({cause}).",
    "dnd_on": "Do not disturb is ON: rings and messages are held; urgent visitors still get through.",
    "dnd_off": "Do not disturb is OFF.",
    "dnd": "Do not disturb toggled ({cause}).",
    "held": "A visitor triggered '{action}' ({cause}), but do not disturb is on: held for later.",
}

PROMPT = (
    "You are a smart doorbell talking to the homeowner. Write ONE short, factual sentence "
    "(max 16 words) about this door event only. Event: {action} (from {cause}). "
    "Visitors today: {visitors}. Do not mention battery, do-not-disturb, names, times, or URLs."
)


def _lm_enabled() -> bool:
    return isinstance(LM, str) and LM.strip().lower() not in _DISABLED_LM_VALUES


def _ollama_base_url() -> str:
    # Prefer 127.0.0.1 over localhost on Windows to avoid ~2 s IPv6 [::1] fallback delays.
    url = (OLLAMA or "http://127.0.0.1:11434").strip().rstrip("/")
    if url.startswith("http://localhost:") or url == "http://localhost":
        url = "http://127.0.0.1" + url[len("http://localhost"):]
    return url


def _format_battery(days_left) -> tuple[str, float | None]:
    """Return (battery_text, numeric_days_or_None) directly from the A1 estimate."""
    if days_left is None or isinstance(days_left, bool):
        return "unknown", None
    try:
        val = float(days_left)
    except (TypeError, ValueError):
        return "unknown", None
    if not math.isfinite(val):
        return "unknown", None
    val = max(0.0, val)
    return f"about {val:.0f} days left", val


def _battery_clause(days_left) -> str:
    battery, val = _format_battery(days_left)
    charge = " Please charge it soon." if val is not None and val < 14 else ""
    return f" Battery: {battery}.{charge}"


def _sanitize_lm_reply(text: str) -> str | None:
    """Reject empty, multi-line, overly long, or off-policy LM outputs."""
    if not isinstance(text, str):
        return None
    lines = [ln.strip().strip('"').strip("'") for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    # Skip chatty preambles like "Sure, here is a sentence:"
    line = lines[1] if len(lines) > 1 and lines[0].endswith(":") else lines[0]
    if not line or len(line) > 120 or len(line.split()) > 22:
        return None
    lower = line.lower()
    forbidden = (
        "http://",
        "https://",
        "www.",
        "as an ai",
        "password",
        "unlock",
        "battery",
        "days left",
        "do not disturb",
        "held for later",
        "urgent",
    )
    if any(bad in lower for bad in forbidden):
        return None
    if line[-1] not in ".!?":
        line += "."
    return line


def make_reply(action, cause, days_left, visitors, key=None):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action)."""
    t0 = time.perf_counter()
    clean_action = str(action).strip() if action else "event"
    clean_cause = str(cause).strip() if cause else "sensor"
    try:
        visitor_count = max(0, int(visitors)) if visitors is not None else 0
    except (TypeError, ValueError):
        visitor_count = 0

    # Urgent events always break through DND and never report as held.
    effective_key = "urgent" if clean_action == "urgent" else (key or clean_action)
    suffix = _battery_clause(days_left)

    global _lm_down_until
    use_lm = (
        _lm_enabled()
        and effective_key not in _TEMPLATE_ONLY_KEYS
        and clean_action not in _TEMPLATE_ONLY_ACTIONS
        and time.monotonic() >= _lm_down_until
    )
    if use_lm:
        model_name = LM.strip()
        timeout = (min(CONNECT_TIMEOUT_S, TIMEOUT_S), TIMEOUT_S)
        try:
            r = requests.post(
                f"{_ollama_base_url()}/api/generate",
                timeout=timeout,
                json=dict(
                    model=model_name,
                    prompt=PROMPT.format(action=clean_action, cause=clean_cause, visitors=visitor_count),
                    stream=False,
                    options=dict(num_predict=32, temperature=0.2),
                ),
            )
            r.raise_for_status()
            clean = _sanitize_lm_reply(r.json().get("response", ""))
            if clean:
                return clean + suffix, f"language model {model_name}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S

    tmpl = TEMPLATES.get(effective_key, "Event: {action} ({cause}).")
    text = tmpl.format(action=clean_action, cause=clean_cause, visitors=visitor_count) + suffix
    return text, "template", round((time.perf_counter() - t0) * 1000, 1)
