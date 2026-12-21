from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class InvoiceFields(BaseModel):
    """The extracted_fields keys the validation reads by type. Any other key is kept as is and returned
    unchanged in BusinessValidationResult.extracted_fields (required-field checks look at all of them)."""

    # The extractor does not type-coerce text fields, so an LLM may return e.g. a numeric po_number; the
    # legacy node accepted that, so numbers are converted to strings here instead of being rejected.
    model_config = ConfigDict(coerce_numbers_to_str=True, extra="allow")

    po_number: str | None = None
    vendor_name: str | None = None
    currency: str | None = None
    # A str as extracted, or a date when it comes back from a human correction in the database.
    invoice_date: str | date | None = None
    total_amount: float | None = None
    tax_amount: float | None = None


class LineItem(BaseModel):
    """One element of State.line_items as produced by parse_fields_node."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    item_code: str | None = None
    description: str | None = None
    quantity: float
    unit_price: float
    line_total: float


class Discrepancy(BaseModel):
    """Same five keys as the discrepancy dicts the LangGraph validators produce."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    field_name: str
    invoice_value: str | None = None
    erp_value: str | None = None
    deviation_pct: float | None = None
    severity: str


class BusinessValidationInput(BaseModel):
    invoice_id: str | None = Field(default=None, description="Echoed back in the result; not used for validation.")
    extracted_fields: InvoiceFields
    line_items: list[LineItem] = Field(default_factory=list)
    discrepancies: list[Discrepancy] = Field(
        default_factory=list,
        description="Discrepancies already found by data validation; the result contains them plus the new ones.",
    )


class BusinessValidationResult(BaseModel):
    """invoice_id is an echo. missing_fields and extracted_fields (with invoice_date normalised) are what
    data_validation_node used to return; discrepancies is the full list, input ones first."""

    invoice_id: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    discrepancies: list[Discrepancy] = Field(default_factory=list)
