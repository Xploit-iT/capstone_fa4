"""ADK Translation Agent.

Migrated from agent/nodes/translator.py (translate_node). Behaviour kept from that node:
- persona from configs/persona.yaml ("translator"), loaded on every invocation;
- Redis translation cache via services.cache (same keys/TTL/payload), checked before the
  model and written only after a valid model response;
- model: Claude Haiku 4.5 on AWS Bedrock Converse, max_tokens=1000 (agent/llm.py: rag_llm),
  region from AWS_REGION defaulting to us-east-1;
- confidence is the model's self-reported value; no calculation is added.

Input is the user message text (raw_extracted_text); output is a TranslationResult.
This module has no transport code, so a future A2A layer can wrap `root_agent` as is.
"""

import os

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import ValidationError

import config as persona
from logging_setup import get_logger
from services import cache

from .errors import InvalidInputError, InvalidTranslationResponseError, TranslationError
from .schemas import TranslationResult

logger = get_logger(__name__)

AGENT_NAME = "translation_agent"
OUTPUT_KEY = "translation_result"

# LiteLLM route to the same Bedrock Converse model as rag_llm in agent/llm.py.
MODEL_ID = "bedrock/converse/global.amazon.nova-2-lite-v1:0"
MAX_OUTPUT_TOKENS = 1000

_INSTRUCTION = """Identify the language of the text in the user message and translate it to English.
Respond with the structured fields only, with no extra commentary."""


def _instruction(_: ReadonlyContext) -> str:
    return f"""{persona.load_persona("translator")}
{_INSTRUCTION}"""


def _input_text(callback_context: CallbackContext) -> str:
    content = callback_context.user_content
    parts = content.parts if content and content.parts else []
    return "\n".join(p.text for p in parts if p.text)


def _response_text(llm_response: LlmResponse) -> str:
    parts = llm_response.content.parts if llm_response.content and llm_response.content.parts else []
    return "".join(p.text for p in parts if p.text and not p.thought)


def parse_translation_response(text: str) -> TranslationResult:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    try:
        return TranslationResult.model_validate_json(cleaned)
    except ValidationError as exc:
        raise InvalidTranslationResponseError(f"Invalid structured translation response: {exc}") from exc


def _to_llm_response(result: TranslationResult) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=result.model_dump_json())]))


def check_cache(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse | None:
    """before_model_callback: validate input, then answer from the translation cache if possible."""
    text = _input_text(callback_context)
    if not text.strip():
        raise InvalidInputError("raw_extracted_text must be a non-empty string")

    cached = cache.get_cached_translation(text)
    if not cached:
        return None

    try:
        result = TranslationResult(
            source_language=cached["language"],
            translated_text=cached["translated"],
            translation_confidence=cached["confidence"],
        )
    except (KeyError, ValidationError):
        logger.warning("Ignoring malformed translation cache entry; translating with the model")
        return None

    logger.info("Translation cache hit (language=%s)", result.source_language)
    return _to_llm_response(result)


def store_in_cache(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """after_model_callback: validate the model output and cache it. Runs only on real model calls.

    Returns the response with its text replaced by the validated, normalized JSON, so ADK's own
    output_schema validation sees the same thing this callback accepted (e.g. no code fences).
    """
    if llm_response.partial:
        return None
    if llm_response.error_code or llm_response.error_message:
        raise TranslationError(f"Model error {llm_response.error_code}: {llm_response.error_message}")

    result = parse_translation_response(_response_text(llm_response))
    cache.set_cached_translation(
        _input_text(callback_context),
        result.source_language,
        result.translated_text,
        result.translation_confidence,
    )
    logger.info("Translated from %s (confidence=%.2f)", result.source_language, result.translation_confidence)
    return llm_response.model_copy(update={"content": _to_llm_response(result).content})


def build_model() -> LiteLlm:
    return LiteLlm(model=MODEL_ID, aws_region_name=os.environ.get("AWS_REGION", "us-east-1"))


def build_translation_agent(model=None) -> LlmAgent:
    return LlmAgent(
        name=AGENT_NAME,
        description=(
            "Detects the language of raw invoice text and translates it to English, "
            "returning the language code, the translation and a confidence score."
        ),
        model=model if model is not None else build_model(),
        instruction=_instruction,
        output_schema=TranslationResult,
        output_key=OUTPUT_KEY,
        generate_content_config=types.GenerateContentConfig(max_output_tokens=MAX_OUTPUT_TOKENS),
        before_model_callback=check_cache,
        after_model_callback=store_in_cache,
    )


root_agent = build_translation_agent()
