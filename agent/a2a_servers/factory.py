"""Builds the A2A Starlette app around an existing ADK root agent (google.adk.a2a.utils.agent_to_a2a.to_a2a)."""

import os

from a2a.types import AgentCapabilities, AgentCard, AgentSkill, HTTPAuthSecurityScheme, SecurityScheme
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import BaseAgent
from starlette.applications import Starlette

from .middleware import BearerAuthMiddleware

CARD_VERSION = "1.0.0"
BEARER_SCHEME = "bearerAuth"


def public_url() -> str:
    """Address other containers use to reach this agent; it is advertised in the Agent Card."""
    url = os.environ.get("A2A_PUBLIC_URL")
    if not url:
        raise RuntimeError("A2A_PUBLIC_URL must be set (e.g. http://translation-agent:8010)")
    return url.rstrip("/") + "/"


def build_card(*, name: str, description: str, skill: AgentSkill, input_mode: str, output_mode: str) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        url=public_url(),
        version=CARD_VERSION,
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=[input_mode],
        default_output_modes=[output_mode],
        skills=[skill],
        security_schemes={
            BEARER_SCHEME: SecurityScheme(
                root=HTTPAuthSecurityScheme(scheme="bearer", description="Shared service token (A2A_AUTH_TOKEN).")
            )
        },
        security=[{BEARER_SCHEME: []}],
    )


def build_app(root_agent: BaseAgent, card: AgentCard) -> Starlette:
    app = to_a2a(root_agent, agent_card=card)
    app.add_middleware(BearerAuthMiddleware, token=os.environ.get("A2A_AUTH_TOKEN", ""))
    return app
