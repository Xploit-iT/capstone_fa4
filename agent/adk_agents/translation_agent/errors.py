class TranslationError(Exception):
    """Base class for all Translation Agent failures."""


class InvalidInputError(TranslationError, ValueError):
    """raw_extracted_text is missing, not a string, or blank."""


class InvalidTranslationResponseError(TranslationError):
    """The model response is not a valid TranslationResult (nothing is cached)."""
