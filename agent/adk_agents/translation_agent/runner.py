"""Standalone execution helpers for the Translation Agent (no LangGraph, no A2A)."""

import asyncio

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import parse_translation_response, root_agent
from .errors import InvalidInputError, TranslationError
from .schemas import TranslationResult

APP_NAME = "invoice_auditor_translation"
USER_ID = "invoice-auditor"


async def translate_text(raw_extracted_text: str, agent: LlmAgent | None = None) -> TranslationResult:
    """Run the agent once on `raw_extracted_text` in a fresh in-memory session.

    Raises InvalidInputError for blank/non-string input, InvalidTranslationResponseError for an
    unusable model response, and TranslationError for any other failure (e.g. the model call).
    """
    if not isinstance(raw_extracted_text, str) or not raw_extracted_text.strip():
        raise InvalidInputError("raw_extracted_text must be a non-empty string")

    session_service = InMemorySessionService()
    runner = Runner(app_name=APP_NAME, agent=agent or root_agent, session_service=session_service)
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    message = types.Content(role="user", parts=[types.Part(text=raw_extracted_text)])

    final_text = None
    try:
        async for event in runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
            if event.is_final_response() and event.content and event.content.parts:
                final_text = "".join(p.text for p in event.content.parts if p.text)
    except TranslationError:
        raise
    except Exception as exc:
        raise TranslationError(f"Translation failed: {exc}") from exc
    finally:
        await runner.close()

    if not final_text:
        raise TranslationError("The agent produced no final response")
    return parse_translation_response(final_text)


def translate_text_sync(raw_extracted_text: str, agent: LlmAgent | None = None) -> TranslationResult:
    """Blocking wrapper for callers without a running event loop."""
    return asyncio.run(translate_text(raw_extracted_text, agent))
