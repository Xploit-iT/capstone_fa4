class BusinessValidationError(Exception):
    """Base class for all Business Validation Agent failures."""


class InvalidInputError(BusinessValidationError, ValueError):
    """The agent input is not valid JSON or does not match BusinessValidationInput."""


class RulesConfigurationError(BusinessValidationError):
    """configs/rules.yaml is missing a key this agent needs."""


class ErpError(BusinessValidationError):
    """Base class for failures talking to mock-ERP. The invoice is NOT validated when one is raised."""


class ErpUnavailableError(ErpError):
    """mock-ERP could not be reached (connection refused, DNS failure, ...)."""


class ErpTimeoutError(ErpError):
    """mock-ERP did not answer within the HTTP client timeout."""


class ErpHttpError(ErpError):
    """mock-ERP answered with an HTTP error status other than 404."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class MalformedErpResponseError(ErpError):
    """mock-ERP answered 200 but the body is not valid JSON or not the documented shape."""
