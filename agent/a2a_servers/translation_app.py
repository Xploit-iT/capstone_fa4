"""A2A server for the ADK Translation Agent.

    uvicorn a2a_servers.translation_app:app --host 0.0.0.0 --port 8010

Agent Card: GET /.well-known/agent-card.json. Request: a single text part holding raw_extracted_text.
Response: one artifact whose text is the JSON of TranslationResult.
"""

from a2a.types import AgentSkill

from adk_agents.translation_agent.agent import root_agent

from .factory import build_app, build_card

SKILL = AgentSkill(
    id="translate_invoice_text",
    name="Translate invoice text",
    description=(
        "Detects the language of raw invoice text and translates it to English. Send the invoice text as a "
        "single text part. Returns JSON with source_language (ISO 639-1 code), translated_text and "
        "translation_confidence (0 to 1, self-reported by the model)."
    ),
    tags=["invoice", "translation", "language-detection"],
    examples=["Factura n.º INV-2024-0042 ... Total: 1.250,00 EUR"],
    input_modes=["text/plain"],
    output_modes=["application/json"],
)

app = build_app(
    root_agent,
    build_card(
        name=root_agent.name,
        description=root_agent.description,
        skill=SKILL,
        input_mode="text/plain",
        output_mode="application/json",
    ),
)
