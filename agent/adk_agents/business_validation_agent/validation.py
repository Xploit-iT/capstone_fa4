"""Deterministic validation of an extracted invoice: required fields, invoice_date normalisation, invoice
total arithmetic, and business rules against mock-ERP.

This is the full port of the former LangGraph validate_data and validate_business nodes
(data_validation_node, business_validation_node and _pct_diff, which lived in agent/nodes/validator.py,
now removed). The checks, their order, tolerances, severities, field names and rounding are the same.
No LLM is involved anywhere in this module.

Intended differences from the old nodes: ERP data arrives validated (see erp.py), typed errors replace
raw exceptions, a non-string, non-date invoice_date counts as unparseable instead of raising TypeError,
and a total check is skipped when the input already carries that discrepancy.
"""

import datetime

from dateutil import parser as dateutil_parser

from config import load_rules
from logging_setup import get_logger

from .erp import ErpGateway
from .errors import RulesConfigurationError
from .schemas import BusinessValidationInput, BusinessValidationResult

logger = get_logger(__name__)

_CURRENCY_ACTION_SEVERITY = {"reject": "high", "manual_review": "medium", "flag": "low"}

_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y")


def _pct_diff(invoice_value: float, erp_value: float) -> float:
    if erp_value == 0:
        return 0.0 if invoice_value == 0 else 1.0

    return abs(invoice_value - erp_value) / abs(erp_value)


def _rule_values(rules: dict) -> dict:
    try:
        return {
            "required_fields": rules["required_fields"],
            "accepted_currencies": rules["accepted_currencies"],
            "currency_action": rules["validation_policies"]["invalid_currency_action"],
            "total_amount_pct": rules["tolerances"]["total_amount_pct"],
            "unit_price_pct": rules["tolerances"]["unit_price_pct"],
            "quantity_pct": rules["tolerances"]["quantity_pct"],
            "tax_pct": rules["tolerances"]["tax_pct"],
        }
    except (KeyError, TypeError) as exc:
        raise RulesConfigurationError(f"rules.yaml is missing a key required by business validation: {exc}") from exc


def _validate_and_normalize_date(fields: dict, missing_fields: list) -> None:
    """Rewrite fields["invoice_date"] as an ISO date, or set it to None and report it as missing."""
    date_value = fields.get("invoice_date")
    if not date_value:
        return

    if isinstance(date_value, datetime.date):  # e.g. a human correction cast to a date by services.db
        fields["invoice_date"] = date_value.isoformat()
        return

    if isinstance(date_value, str):
        for fmt in _DATE_FORMATS:
            try:
                fields["invoice_date"] = datetime.datetime.strptime(date_value, fmt).date().isoformat()
                return
            except ValueError:
                continue

        try:
            fields["invoice_date"] = dateutil_parser.parse(date_value, dayfirst=True).date().isoformat()
            return
        except (ValueError, OverflowError):
            pass

    fields["invoice_date"] = None
    if "invoice_date" not in missing_fields:
        missing_fields.append("invoice_date")


def _add_total_checks(fields, line_items, rule: dict, discrepancies: list[dict]) -> None:
    """Invoice total versus the sum of line totals (plus tax). Port of data_validation_node."""
    total_amount = fields.total_amount
    if not (total_amount and line_items):
        return

    tax_amount = fields.tax_amount
    already_found = {d["field_name"] for d in discrepancies}
    line_sum = sum(item.line_total for item in line_items)

    if tax_amount is None:
        if "total_amount_arithmetic" in already_found:
            return
        deviation = abs(line_sum - total_amount) / total_amount
        # A missing tax_amount may just mean the extractor missed it; erp.sku_master.gst_rate is a flat 10%,
        # so a total matching line_sum + 10% is accepted too (same assumption as data_validation_node).
        tax_inclusive_deviation = abs(line_sum * 1.10 - total_amount) / total_amount
        if deviation > rule["total_amount_pct"] and tax_inclusive_deviation > rule["tax_pct"]:
            discrepancies.append(
                {
                    "field_name": "total_amount_arithmetic",
                    "invoice_value": str(total_amount),
                    "erp_value": str(line_sum),
                    "deviation_pct": round(deviation, 4),
                    "severity": "medium",
                }
            )
        return

    if "tax_calculation" in already_found:
        return
    expected_total = line_sum + tax_amount
    tax_deviation = abs(expected_total - total_amount) / total_amount
    if tax_deviation > rule["tax_pct"]:
        discrepancies.append(
            {
                "field_name": "tax_calculation",
                "invoice_value": str(total_amount),
                "erp_value": str(expected_total),
                "deviation_pct": round(tax_deviation, 4),
                "severity": "medium",
            }
        )


def validate_business(
    invoice: BusinessValidationInput, erp: ErpGateway, rules: dict | None = None
) -> BusinessValidationResult:
    """Validate the invoice and return missing fields, the normalised extracted fields and the full
    discrepancy list (the input's existing discrepancies first, then the new findings)."""
    rule = _rule_values(rules if rules is not None else load_rules())
    fields = invoice.extracted_fields
    line_items = invoice.line_items
    discrepancies = [d.model_dump() for d in invoice.discrepancies]

    # Unset and None values are dropped, like parse_fields_node does, so the returned dict only holds what exists.
    extracted_fields = {k: v for k, v in fields.model_dump(mode="json").items() if v is not None}
    missing_fields = [f for f in rule["required_fields"] if not extracted_fields.get(f)]
    _validate_and_normalize_date(extracted_fields, missing_fields)

    # The total checks run before the ERP checks, as validate_data ran before validate_business, so a missing
    # PO does not hide a total mismatch and the ERP tax check can still clear a tax_calculation flag.
    _add_total_checks(fields, line_items, rule, discrepancies)

    po_number = fields.po_number
    po = erp.get_purchase_order(po_number) if po_number else None

    invoice_currency = fields.currency
    if invoice_currency and invoice_currency not in rule["accepted_currencies"]:
        discrepancies.append(
            {
                "field_name": "currency_not_accepted",
                "invoice_value": invoice_currency,
                "erp_value": ", ".join(rule["accepted_currencies"]),
                "deviation_pct": None,
                "severity": _CURRENCY_ACTION_SEVERITY.get(rule["currency_action"], "medium"),
            }
        )

    if po is None:
        discrepancies.append(
            {
                "field_name": "po_number",
                "invoice_value": po_number,
                "erp_value": None,
                "deviation_pct": None,
                "severity": "high",
            }
        )
        return _result(invoice, missing_fields, extracted_fields, discrepancies)

    vendor = erp.get_vendor(po.vendor_id)
    invoice_vendor = (fields.vendor_name or "").strip().lower()

    # A vendor id on the PO that mock-ERP does not know (404) is skipped silently, as in the legacy node.
    known_names = {vendor.vendor_name.strip().lower()} if vendor else set()
    if vendor:
        aliases = (rules if rules is not None else load_rules()).get("vendor_aliases", {}) or {}
        known_names.update(str(a).strip().lower() for a in aliases.get(vendor.vendor_id, []))

    if vendor and invoice_vendor and invoice_vendor not in known_names:
        discrepancies.append(
            {
                "field_name": "vendor_name",
                "invoice_value": fields.vendor_name,
                "erp_value": vendor.vendor_name,
                "deviation_pct": None,
                "severity": "high",
            }
        )

    if invoice_currency and invoice_currency != po.currency:
        discrepancies.append(
            {
                "field_name": "currency",
                "invoice_value": invoice_currency,
                "erp_value": po.currency,
                "deviation_pct": None,
                "severity": "medium",
            }
        )

    po_lines_by_sku = {li.sku_code: li for li in po.line_items}
    for item in line_items:
        po_line = po_lines_by_sku.get(item.item_code)
        if po_line is None and not item.item_code:
            continue  # invoices without SKU codes cannot be matched to a PO line or SKU
        if po_line is None:
            sku = erp.get_sku(item.item_code)
            if sku is None:
                discrepancies.append(
                    {
                        "field_name": f"unknown_sku:{item.item_code}",
                        "invoice_value": item.item_code,
                        "erp_value": None,
                        "deviation_pct": None,
                        "severity": "medium",
                    }
                )
            continue

        qty_dev = _pct_diff(item.quantity, po_line.quantity)
        if qty_dev > rule["quantity_pct"]:
            discrepancies.append(
                {
                    "field_name": f"quantity:{item.item_code}",
                    "invoice_value": str(item.quantity),
                    "erp_value": str(po_line.quantity),
                    "deviation_pct": round(qty_dev, 4),
                    "severity": "medium",
                }
            )

        price_dev = _pct_diff(item.unit_price, po_line.unit_price)
        if price_dev > rule["unit_price_pct"]:
            discrepancies.append(
                {
                    "field_name": f"unit_price:{item.item_code}",
                    "invoice_value": str(item.unit_price),
                    "erp_value": str(po_line.unit_price),
                    "deviation_pct": round(price_dev, 4),
                    "severity": "medium",
                }
            )

    # ERP-grounded tax check using each SKU's gst_rate.
    tax_amount = fields.tax_amount
    if tax_amount is not None and line_items:
        expected_tax = 0.0
        all_rates_known = True
        for item in line_items:
            sku = erp.get_sku(item.item_code)
            if sku is None or sku.gst_rate is None:
                all_rates_known = False
                break
            expected_tax += item.line_total * (sku.gst_rate / 100)

        if all_rates_known:
            tax_dev = _pct_diff(tax_amount, expected_tax)
            if tax_dev > rule["tax_pct"]:
                discrepancies.append(
                    {
                        "field_name": "tax_calculation_erp",
                        "invoice_value": str(tax_amount),
                        "erp_value": str(round(expected_tax, 2)),
                        "deviation_pct": round(tax_dev, 4),
                        "severity": "medium",
                    }
                )
            else:
                # ERP evidence says the tax is correct: drop data validation's cruder tax_calculation flag.
                discrepancies[:] = [d for d in discrepancies if d.get("field_name") != "tax_calculation"]

    return _result(invoice, missing_fields, extracted_fields, discrepancies)


def _result(invoice, missing_fields: list, extracted_fields: dict, discrepancies: list) -> BusinessValidationResult:
    logger.info(
        "Validation: %d missing field(s), %d discrepancy(ies) total", len(missing_fields), len(discrepancies)
    )
    return BusinessValidationResult(
        invoice_id=invoice.invoice_id,
        missing_fields=missing_fields,
        extracted_fields=extracted_fields,
        discrepancies=discrepancies,
    )
