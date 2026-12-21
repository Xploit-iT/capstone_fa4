"""A2A server for the ADK Business Validation Agent.

    uvicorn a2a_servers.validation_app:app --host 0.0.0.0 --port 8011

Agent Card: GET /.well-known/agent-card.json. Request: a single text part holding the JSON of
BusinessValidationInput. Response: one artifact whose text is the JSON of BusinessValidationResult.
"""

from a2a.types import AgentSkill

from adk_agents.business_validation_agent.agent import root_agent

from .factory import build_app, build_card

SKILL = AgentSkill(
    id="validate_invoice_business_rules",
    name="Validate invoice against ERP",
    description=(
        "Deterministic (no LLM) full validation of an extracted invoice: required fields, invoice date "
        "normalisation, invoice total against the line items, and business rules against mock-ERP (vendor, "
        "purchase order, currency, line-item quantity and unit price, SKU existence, tax), using the "
        "tolerances in rules.yaml. Send the JSON of BusinessValidationInput (invoice_id, extracted_fields, "
        "line_items, discrepancies) as a single text part. Returns JSON with invoice_id, missing_fields[], "
        "extracted_fields (invoice_date normalised) and discrepancies[]; an ERP failure makes the task fail "
        "rather than returning a clean result."
    ),
    tags=["invoice", "validation", "erp", "deterministic"],
    examples=['{"invoice_id": "inv-1", "extracted_fields": {"po_number": "PO-1001"}, "line_items": []}'],
    input_modes=["application/json"],
    output_modes=["application/json"],
)

app = build_app(
    root_agent,
    build_card(
        name=root_agent.name,
        description=root_agent.description,
        skill=SKILL,
        input_mode="application/json",
        output_mode="application/json",
    ),
)
