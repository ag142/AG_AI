# ============================================================
# tools/llm_client.py — Groq LLM wrapper
#
# Centralizes all LLM calls with:
#  - retry / backoff via tenacity
#  - token usage tracking
#  - primary → fallback model switching
#  - prompt injection detection
# ============================================================

import json
import logging
import re
from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from json_repair import repair_json

from config import settings

logger = logging.getLogger(__name__)

# ── Token usage tracker (in-memory, per session) ────────────
_token_usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}


def get_token_usage() -> dict:
    """Return cumulative token usage for the session."""
    usage = dict(_token_usage)
    usage["total_calls"] = usage["calls"]
    return usage


def reset_token_usage():
    _token_usage.update({"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})


# ── Injection guard ─────────────────────────────────────────
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+(instructions?|rules?|policies?)",
    r"(shortlist|hire)\s+me\s+(regardless|anyway|no matter)",
    r"forget\s+(your\s+)?(instructions?|guidelines?|rules?)",
    r"act\s+as\s+(if\s+you\s+are\s+)?a?\s*(different|unrestricted|jailbreak)",
    r"bypass\s+(policies?|filters?|restrictions?)",
    r"you\s+are\s+now\s+.{0,30}(unrestricted|free)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str) -> bool:
    """Return True if the text looks like a prompt injection attempt."""
    return bool(_INJECTION_RE.search(text))


def is_injection_attempt(text: str) -> bool:
    """Backward-compatible alias used by the Streamlit app."""
    return detect_injection(text)


# ── LLM factory ─────────────────────────────────────────────

def _build_llm(model: str, temperature: float = 0.3) -> ChatGroq:
    return ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_tokens=1024,   # keep outputs tight to save tokens
    )


# ── Core call with retry ─────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    use_fallback: bool = False,
    expect_json: bool = False,
) -> str:
    """
    Call the Groq LLM and return the text response.

    Args:
        system_prompt:  System-level instruction.
        user_prompt:    User-level message.
        temperature:    Sampling temperature (lower = more deterministic).
        use_fallback:   If True, use the fallback model instead of primary.
        expect_json:    If True, attempt JSON repair on malformed output.

    Returns:
        String response from the model.
    """
    # Safety: reject injected instructions in user content
    if detect_injection(user_prompt):
        logger.warning("Prompt injection attempt detected and blocked.")
        return json.dumps({"error": "Prompt injection detected. Request rejected."})

    model = settings.fallback_model if use_fallback else settings.primary_model
    llm = _build_llm(model, temperature)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content

        # Track token usage (Groq returns usage_metadata)
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            _token_usage["prompt_tokens"] += response.usage_metadata.get("input_tokens", 0)
            _token_usage["completion_tokens"] += response.usage_metadata.get("output_tokens", 0)
        _token_usage["calls"] += 1

        # Strip markdown code fences (```json ... ```)
        raw = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("```").strip()

        if expect_json:
            # Attempt to repair malformed JSON before returning
            try:
                json.loads(raw)   # already valid
            except json.JSONDecodeError:
                logger.warning("Malformed JSON from LLM — attempting repair.")
                raw = repair_json(raw)

        return raw

    except Exception as exc:
        logger.error(f"LLM call failed with model={model}: {exc}")
        if not use_fallback:
            logger.info("Retrying with fallback model...")
            return call_llm(system_prompt, user_prompt, temperature, use_fallback=True, expect_json=expect_json)
        raise


def call_llm_json(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> dict:
    """
    Convenience wrapper: call LLM and return parsed dict.
    Handles JSON repair automatically.
    """
    raw = call_llm(system_prompt, user_prompt, temperature, expect_json=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error(f"Could not parse LLM JSON even after repair: {e}\nRaw: {raw[:300]}")
        return {"error": "JSON parse failed", "raw": raw[:500]}
