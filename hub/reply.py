"""
hub/reply.py -- the short reply for the owner: a small language model if one is running, else a template.

The language model runs OFFLINE on your laptop with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b        (about 400 MB, once)
Ollama then serves it at http://localhost:11434. Nothing leaves the laptop.

Improve this file: the prompt, the model, what happens when the model is slow or says something odd.
"""
import os
import time

import requests

LM = os.environ.get("HUB_LM", "qwen2.5:0.5b")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait

TEMPLATES = {
    "visitor": "Someone is at the door ({cause}). Visitor #{visitors} today.",
    "ring": "A visitor asked you to come to the door ({cause}).",
    "message": "A visitor wants to leave a message ({cause}).",
    "cancel": "The visitor cancelled ({cause}); nothing to do.",
    "urgent": "URGENT: a visitor needs you at the door now ({cause}).",
    "dnd_on": "Do not disturb is ON: rings and messages are held; urgent visitors still get through.",
    "dnd_off": "Do not disturb is OFF.",
    "held": "A visitor triggered '{action}' ({cause}), but do not disturb is on: held for later.",
}

PROMPT = (
    "You are a smart doorbell talking to the homeowner. Write ONE short, factual sentence "
    "(max 20 words) about this event. Event: {action} (from {cause}). "
    "Visitors today: {visitors}. Battery: {battery}. "
    "Do not invent names, times, URLs, or extra details."
)


def _sanitize_lm_reply(text: str) -> str | None:
    """Reject empty, multi-line, overly long, or off-policy LM outputs."""
    lines = [ln.strip().strip('"').strip("'") for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    # Skip chatty preambles like "Sure, here is a sentence:"
    line = lines[1] if len(lines) > 1 and lines[0].endswith(":") else lines[0]
    if not line or len(line) > 160 or len(line.split()) > 28:
        return None
    lower = line.lower()
    if any(bad in lower for bad in ("http://", "https://", "www.", "as an ai", "password", "unlock")):
        return None
    return line


def make_reply(action, cause, days_left, visitors, key=None):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action)."""
    battery = f"about {days_left:.0f} days left" if days_left is not None else "unknown"
    t0 = time.perf_counter()
    global _lm_down_until
    if LM.lower() != "none" and key not in ("dnd_on", "dnd_off", "held") and time.monotonic() >= _lm_down_until:
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(action=action, cause=cause, visitors=visitors, battery=battery),
                stream=False, options=dict(num_predict=40, temperature=0.3)))
            r.raise_for_status()
            clean = _sanitize_lm_reply(r.json().get("response", ""))
            if clean:
                if days_left is not None and days_left < 14 and "charge" not in clean.lower():
                    clean += " Please charge it soon."
                return clean, f"language model {LM}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S
    tmpl = TEMPLATES.get(key or action, "Event: {action} ({cause}).")
    text = tmpl.format(action=action, cause=cause or "sensor", visitors=visitors)
    text += f" Battery: {battery}." + (" Please charge it soon." if days_left is not None and days_left < 14 else "")
    return text, "template", round((time.perf_counter() - t0) * 1000, 1)
