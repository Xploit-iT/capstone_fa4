"""ADK Business Validation Agent.

Migrated from the former validate_data and validate_business LangGraph nodes (agent/nodes/validator.py,
now removed). It validates required fields, invoice_date, invoice totals and ERP rules. It is deterministic: a custom
BaseAgent that calls no LLM, because the legacy logic is a set of rule checks against mock-ERP and
a model must not be able to invent or override validation results.

- Input: the user message text, a JSON object matching BusinessValidationInput.
- ERP data: mock-ERP only, through the erp-mcp MCP server (see erp.py).
- Output: the final event's text is the JSON of BusinessValidationResult; the same object is in
  session state under OUTPUT_KEY.
- Failures raise the typed errors in errors.py; they are never turned into a "clean" result.

This module has no transport code, so a future A2A layer can wrap `root_agent` as is.
"""

import asyncio
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import ValidationError

from logging_setup import get_logger

from .erp import ErpGateway
from .errors import InvalidInputError
from .schemas import BusinessValidationInput
from .validation import validate_business

logger = get_logger(__name__)

AGENT_NAME = "business_validation_agent"
OUTPUT_KEY = "business_validation_result"


def parse_input(text: str) -> BusinessValidationInput:
    if not text or not text.strip():
        raise InvalidInputError("Input must be a JSON object, got an empty message")
    try:
        return BusinessValidationInput.model_validate_json(text)
    except ValidationError as exc:
        raise InvalidInputError(f"Input does not match BusinessValidationInput: {exc}") from exc


def _input_text(ctx: InvocationContext) -> str:
    content = ctx.user_content
    parts = content.parts if content and content.parts else []
    return "\n".join(p.text for p in parts if p.text)


class BusinessValidationAgent(BaseAgent):
    # Override only to inject a different ERP gateway (e.g. in tests); defaults to the real erp-mcp one.
    erp: Any = None

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        invoice = parse_input(_input_text(ctx))
        gateway = self.erp or ErpGateway()

        # ErpGateway makes blocking MCP calls; keep them off the event loop.
        result = await asyncio.to_thread(validate_business, invoice, gateway)

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text=result.model_dump_json())]),
            actions=EventActions(state_delta={OUTPUT_KEY: result.model_dump()}),
        )


def build_business_validation_agent(erp: Any = None) -> BusinessValidationAgent:
    return BusinessValidationAgent(
        name=AGENT_NAME,
        description=(
            "Validates an extracted invoice: required fields, invoice date normalisation, invoice total against "
            "the line items, and vendor, purchase order, currency, line-item quantity and unit price and tax "
            "against mock-ERP records, using the configured tolerances. Returns the missing fields, the "
            "normalised extracted fields and the discrepancies. Deterministic; does not use an LLM."
        ),
        erp=erp,
    )


root_agent = build_business_validation_agent()
