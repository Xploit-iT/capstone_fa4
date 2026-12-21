from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranslationInput(BaseModel):
    """Input contract. The agent itself receives this text as the user message."""

    raw_extracted_text: str = Field(description="Raw text extracted from an invoice, in any language.")

    @field_validator("raw_extracted_text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("raw_extracted_text must not be blank")
        return value


# Output contract; field names match the keys translate_node returns to LangGraph.
# Constraints are enforced with validators, not Field(min/max) arguments, so the JSON schema
# sent to the model stays free of keywords some providers reject. No class docstring on purpose:
# pydantic would put it in the schema "description" that is sent to the model.
class TranslationResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    source_language: str = Field(description="Two-letter ISO 639-1 code of the language of the text.")
    translation_confidence: float = Field(
        description="A number between 0 and 1 reflecting your translation confidence."
    )
    translated_text: str = Field(description="The full English translation.")

    @field_validator("source_language")
    @classmethod
    def _language_fits_column(cls, value: str) -> str:
        # audit.invoice_audit.source_language is VARCHAR(8).
        if not value or len(value) > 8:
            raise ValueError("source_language must be 1-8 characters")
        return value

    @field_validator("translation_confidence")
    @classmethod
    def _confidence_in_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("translation_confidence must be between 0 and 1")
        return value

    @field_validator("translated_text")
    @classmethod
    def _translation_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("translated_text must not be empty")
        return value
