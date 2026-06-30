"""
Optional LLM processing after ASR.

This module is a placeholder you can wire to Gemma, OpenAI, Sarvam, etc.
It receives a finalized transcript and returns structured insights for the overlay.
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("vitt-overlay-server.llm")

LLM_ENABLED = os.getenv("VITT_LLM_ENABLED", "false").lower() in ("1", "true", "yes")


async def process_transcript(
    transcript: str,
    *,
    sessionid: str = "",
    userid: str = "",
) -> dict[str, Any] | None:
    """
    Process a finalized ASR transcript.

    Returns a dict suitable for chat-with-ai-response, or None if LLM is disabled
    or the transcript is empty.
    """
    text = transcript.strip()
    if not text:
        return None

    if not LLM_ENABLED:
        log.debug("LLM disabled; skipping transcript processing session=%s", sessionid)
        return None

    # Placeholder: replace with your Gemma / API call.
    log.info("LLM processing transcript session=%s len=%s", sessionid, len(text))

    return {
        "transcript": text,
        "ai_prompt": (
            "**Detected from speech:**\n"
            f"- Utterance: {text}\n"
            "- _(Wire `llm.py` to your model for real suggestions.)_"
        ),
        "ai_chat": f"Heard: **{text}**",
    }
