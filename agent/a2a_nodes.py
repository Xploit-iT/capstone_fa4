"""LangGraph nodes that call the ADK agents over A2A.

Replacements for translate_node and for the former validate_data + validate_business nodes (same state
keys out, the validation node also returns missing_fields and the normalised extracted_fields):

    LangGraph node -> A2AAgentClient -> ADK agent (A2A server) -> A2A response -> LangGraph state update

A failed call raises an A2AError, which the existing handler in main.py records as a failed invoice. A failed
validation is never turned into an empty discrepancy list.
"""

import threading

from pydantic import ValidationError

from a2a_client import A2AAgentClient, A2AInvalidRequestError, A2AProtocolError
from adk_agents.business_validation_agent.schemas import BusinessValidationInput, BusinessValidationResult
from adk_agents.translation_agent.schemas import TranslationInput, TranslationResult
from logging_setup import get_logger
from state import State

logger = get_logger(__name__)

TRANSLATION_AGENT_NAME = "translation_agent"
VALIDATION_AGENT_NAME = "business_validation_agent"

_clients: dict[str, A2AAgentClient] = {}
_clients_lock = threading.Lock()


def _client(name: str, url_var: str) -> A2AAgentClient:
    """One client per agent, created on first use so importing this module needs no configuration."""
    with _clients_lock:
        if name not in _clients:
            _clients[name] = A2AAgentClient.from_env(name, url_var)
        return _clients[name]


def _parse(model, text: str, client: A2AAgentClient):
    try:
        return model.model_validate_json(text)
    except ValidationError as exc:
        raise A2AProtocolError(
            f"A2A agent {client.expected_name!r} returned a reply that is not a valid {model.__name__}"
        ) from exc


def translate_node_a2a(state: State) -> dict:
    text = state["raw_extracted_text"] or ""
    try:
        TranslationInput(raw_extracted_text=text)
    except ValidationError as exc:
        raise A2AInvalidRequestError("raw_extracted_text must be a non-empty string", agent=TRANSLATION_AGENT_NAME) from exc

    client = _client(TRANSLATION_AGENT_NAME, "TRANSLATION_AGENT_URL")
    reply = client.send_text_sync(text, invoice_id=state.get("invoice_id"))
    result = _parse(TranslationResult, reply, client)

    logger.info("Translated via A2A from %s (confidence=%.2f)", result.source_language, result.translation_confidence)
    return {
        "source_language": result.source_language,
        "translated_text": result.translated_text,
        "translation_confidence": result.translation_confidence,
    }


def business_validation_node_a2a(state: State) -> dict:
    try:
        invoice = BusinessValidationInput.model_validate(
            {
                "invoice_id": state.get("invoice_id"),
                "extracted_fields": state.get("extracted_fields") or {},
                "line_items": state.get("line_items") or [],
                "discrepancies": state.get("discrepancies") or [],
            }
        )
    except ValidationError as exc:
        raise A2AInvalidRequestError(
            f"State does not match BusinessValidationInput ({exc.error_count()} error(s))", agent=VALIDATION_AGENT_NAME
        ) from exc

    client = _client(VALIDATION_AGENT_NAME, "VALIDATION_AGENT_URL")
    reply = client.send_text_sync(invoice.model_dump_json(), invoice_id=invoice.invoice_id)
    result = _parse(BusinessValidationResult, reply, client)

    logger.info(
        "Validation via A2A: %d missing field(s), %d discrepancy(ies) total",
        len(result.missing_fields),
        len(result.discrepancies),
    )
    return {
        "missing_fields": result.missing_fields,
        "extracted_fields": result.extracted_fields,
        "discrepancies": [d.model_dump() for d in result.discrepancies],
    }
