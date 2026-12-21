"""Standalone execution helpers for the Business Validation Agent (no LangGraph, no A2A)."""

import asyncio

from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import root_agent
from .errors import BusinessValidationError, InvalidInputError
from .schemas import BusinessValidationInput, BusinessValidationResult

APP_NAME = "invoice_auditor_business_validation"
USER_ID = "invoice-auditor"


async def validate_invoice(
    invoice: BusinessValidationInput | dict, agent: BaseAgent | None = None
) -> BusinessValidationResult:
    """Run the agent once on `invoice` in a fresh in-memory session.

    Raises InvalidInputError for input that does not match BusinessValidationInput, an ErpError
    subclass when mock-ERP fails or answers with an unusable body, and BusinessValidationError
    for anything else.
    """
    if isinstance(invoice, dict):
        try:
            invoice = BusinessValidationInput.model_validate(invoice)
        except ValueError as exc:
            raise InvalidInputError(f"Input does not match BusinessValidationInput: {exc}") from exc
    if not isinstance(invoice, BusinessValidationInput):
        raise InvalidInputError("invoice must be a BusinessValidationInput or a dict")

    session_service = InMemorySessionService()
    runner = Runner(app_name=APP_NAME, agent=agent or root_agent, session_service=session_service)
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    message = types.Content(role="user", parts=[types.Part(text=invoice.model_dump_json())])

    final_text = None
    try:
        async for event in runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
            if event.is_final_response() and event.content and event.content.parts:
                final_text = "".join(p.text for p in event.content.parts if p.text)
    except BusinessValidationError:
        raise
    except Exception as exc:
        raise BusinessValidationError(f"Business validation failed: {exc}") from exc
    finally:
        await runner.close()

    if not final_text:
        raise BusinessValidationError("The agent produced no final response")
    return BusinessValidationResult.model_validate_json(final_text)


def validate_invoice_sync(
    invoice: BusinessValidationInput | dict, agent: BaseAgent | None = None
) -> BusinessValidationResult:
    """Blocking wrapper for callers without a running event loop."""
    return asyncio.run(validate_invoice(invoice, agent))


def validate_state(state: dict, agent: BaseAgent | None = None) -> dict:
    """LangGraph State in, {"missing_fields", "extracted_fields", "discrepancies"} out: what the former
    validate_data and validate_business nodes returned together.

    Not used by agent/graph.py, which calls the agent over A2A. Blocking; call it from a sync node (not from a running event loop).
    """
    invoice = {
        "invoice_id": state.get("invoice_id"),
        "extracted_fields": state.get("extracted_fields") or {},
        "line_items": state.get("line_items") or [],
        "discrepancies": state.get("discrepancies") or [],
    }
    result = validate_invoice_sync(invoice, agent).model_dump()
    return {key: result[key] for key in ("missing_fields", "extracted_fields", "discrepancies")}
