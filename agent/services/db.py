import hashlib
import operator
import os
import re
import uuid
from datetime import date
from decimal import Decimal
from typing import Any


from sqlalchemy import create_engine, select, delete, func, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import sessionmaker


from services.db_models import (
    Discrepancy,
    HumanFeedback,
    InvoiceAudit,
    InvoiceLineItem,
    RevalidationHistory,
)

_NUMERIC_FEEDBACK_FIELDS = {"total_amount", "tax_amount"}
_DATE_FEEDBACK_FIELDS = {"invoice_date"}


def _cast_feedback_value(field_name: str, value):
    if value is None:
        return value
    if field_name in _NUMERIC_FEEDBACK_FIELDS:
        try:
            return float(str(value).replace(",", "").strip())
        except ValueError:
            return value
    if field_name in _DATE_FEEDBACK_FIELDS:
        try:
            return date.fromisoformat(str(value).strip())
        except ValueError:
            return value
    return value


def _coerce_decimals(obj):
    """Recursively convert decimal.Decimal to float.

    Postgres NUMERIC columns come back from SQLAlchemy as Decimal, but the
    normal extraction pipeline (nodes/extractor.py, LLM output) produces plain
    floats/ints. Revalidation feeds DB-sourced values into the same validator
    nodes (nodes/validator.py), so types must match or arithmetic like
    `line_sum + tax_amount` raises TypeError: Decimal + float.
    """
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _coerce_decimals(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_decimals(v) for v in obj]
    return obj


def _json_safe(obj):
    """Recursively convert date/datetime/Decimal values to JSON-serializable
    primitives.

    Discrepancy rows (main.py's revalidate loop) can carry raw date/datetime
    values straight through (e.g. an invoice_date mismatch), and psycopg2's
    JSON codec has no default converter for those - unlike _coerce_decimals,
    which only handles Decimal and is used to feed validator nodes, where
    real date objects (not strings) are still needed for comparisons.
    """
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _build_engine():
    dsn = (
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', '5432')}"
        f"/{os.environ['POSTGRES_DB']}"
    )
    return create_engine(dsn, pool_size=5, pool_pre_ping=True)


engine = _build_engine()
SessionLocal = sessionmaker(bind=engine)


def _row_to_dict(obj) -> dict:
    """Convert an ORM instance to a plain dict so callers keep using .get()/[] like before."""
    return {c.name: getattr(obj, c.name) for c in obj.__table__.columns}


def compute_checksum(file_path: str) -> str:
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def checksum_exists(checksum: str) -> bool:
    with SessionLocal() as session:
        result = session.execute(
            select(InvoiceAudit.invoice_id).where(InvoiceAudit.file_checksum == checksum)
        ).first()
        return result is not None


def get_invoice_id_by_checksum(checksum: str) -> str | None:
    with SessionLocal() as session:
        return session.execute(
            select(InvoiceAudit.invoice_id).where(InvoiceAudit.file_checksum == checksum)
        ).scalar_one_or_none()


_MONTH_NUMBERS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "jan", "enero", "ene", "januar"),
            ("february", "feb", "febrero", "februar"),
            ("march", "mar", "marzo", "märz", "maerz"),
            ("april", "apr", "abril"),
            ("may", "mayo", "mai"),
            ("june", "jun", "junio", "juni"),
            ("july", "jul", "julio", "juli"),
            ("august", "aug", "agosto"),
            ("september", "sep", "sept", "septiembre", "setiembre"),
            ("october", "oct", "octubre", "oktober"),
            ("november", "nov", "noviembre"),
            ("december", "dec", "diciembre", "dezember", "dez"),
        ],
        start=1,
    )
    for name in names
}
_ISO_DATE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_NUMERIC_DATE = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})")
_DAY_MONTH_NAME_YEAR = re.compile(
    r"(\d{1,2})(?:st|nd|rd|th)?\.?\s*(?:de\s+)?([^\W\d_]+)\.?,?\s*(?:de\s+)?(\d{4})", re.IGNORECASE
)
_MONTH_NAME_DAY_YEAR = re.compile(r"([^\W\d_]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.IGNORECASE)


def _normalize_invoice_date(value) -> date | None:
    """Parse an LLM-extracted invoice date into a DATE.

    Returns None when the value is missing, unrecognised, or ambiguous (e.g. 05/01/2024 could be 5 Jan or
    1 May). The raw string is still kept in extracted_raw, so nothing is lost."""
    if not isinstance(value, str):
        return None
    text_value = value.strip()
    try:
        if m := _ISO_DATE.fullmatch(text_value):
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := _NUMERIC_DATE.fullmatch(text_value):
            first, second, year = int(m[1]), int(m[2]), int(m[3])
            if first > 12 >= second:
                day, month = first, second
            elif second > 12 >= first:
                day, month = second, first
            elif first == second:
                day = month = first
            else:
                return None
            return date(year, month, day)
        if m := _DAY_MONTH_NAME_YEAR.fullmatch(text_value):
            month = _MONTH_NUMBERS.get(m[2].lower())
            return date(int(m[3]), month, int(m[1])) if month else None
        if m := _MONTH_NAME_DAY_YEAR.fullmatch(text_value):
            month = _MONTH_NUMBERS.get(m[1].lower())
            return date(int(m[3]), month, int(m[2])) if month else None
    except ValueError:
        return None
    return None


def save_invoice_audit_record(
    invoice_id: str,
    validation_status: str,
    recommendation: str | None,
    fields: dict,
    audit: dict,
    discrepancies: list,
    line_items: list,
) -> None:
    """Upsert the invoice_audit row and replace its line items and discrepancies in ONE transaction.

    `fields` are the extracted invoice fields (stored as extracted_raw); `audit` carries the pipeline
    metadata (file_path, file_checksum, extraction_method, raw/translated text, source_language,
    translation_confidence).
    """
    values = {
        "invoice_id": invoice_id,
        "file_path": audit.get("file_path"),
        "file_checksum": audit.get("file_checksum"),
        "extraction_method": audit.get("extraction_method"),
        "raw_extracted_text": audit.get("raw_extracted_text"),
        "translated_text": audit.get("translated_text"),
        "source_language": audit.get("source_language"),
        "translation_confidence": audit.get("translation_confidence"),
        "invoice_number": fields.get("invoice_number"),
        "vendor_name": fields.get("vendor_name"),
        "po_number": fields.get("po_number"),
        "invoice_date": _normalize_invoice_date(fields.get("invoice_date")),
        "currency": fields.get("currency"),
        "total_amount": fields.get("total_amount"),
        "validation_status": validation_status,
        "recommendation": recommendation,
        "extracted_raw": fields,
        "thread_id": invoice_id,
    }

    stmt = pg_insert(InvoiceAudit.__table__).values(**values)
    # Re-saves (revalidation after human corrections) must refresh the header columns that queries use,
    # not only status; otherwise corrected totals/numbers never reach the audit table.
    stmt = stmt.on_conflict_do_update(
        index_elements=[InvoiceAudit.__table__.c.file_checksum],
        set_={k: stmt.excluded[k] for k in values if k not in ("invoice_id", "file_checksum")},
    )

    with SessionLocal() as session, session.begin():
        session.execute(stmt)
        if line_items:
            session.execute(delete(InvoiceLineItem).where(InvoiceLineItem.invoice_id == invoice_id))
            session.add_all(
                [
                    InvoiceLineItem(
                        invoice_id=invoice_id,
                        line_number=i,
                        item_code=item.get("item_code"),
                        description=item.get("description"),
                        quantity=item.get("quantity"),
                        unit_price=item.get("unit_price"),
                        line_total=item.get("line_total"),
                    )
                    for i, item in enumerate(line_items, start=1)
                ]
            )
        session.execute(delete(Discrepancy).where(Discrepancy.invoice_id == invoice_id))
        session.add_all(
            [
                Discrepancy(
                    invoice_id=invoice_id,
                    field_name=d.get("field_name"),
                    invoice_value=d.get("invoice_value"),
                    erp_value=d.get("erp_value"),
                    deviation_pct=d.get("deviation_pct"),
                    severity=d.get("severity"),
                )
                for d in discrepancies
            ]
        )


def get_discrepancies(invoice_id: str) -> list[dict]:
    target_id = (invoice_id or "").strip()
    with SessionLocal() as session:
        try:
            u = uuid.UUID(target_id)
        except (ValueError, AttributeError):
            u = session.execute(
                select(InvoiceAudit.invoice_id).where(
                    func.lower(InvoiceAudit.invoice_number) == target_id.lower()
                )
            ).scalar_one_or_none()
            if not u:
                return []
        rows = session.execute(
            select(Discrepancy).where(Discrepancy.invoice_id == u)
        ).scalars().all()
        return [_row_to_dict(r) for r in rows]


def insert_revalidation_attempts(attempts: list[dict]) -> None:
    """Persist every loop iteration of a /revalidate run (main.py) so reviewers
    can see why an invoice was rejected initially and why it was accepted."""
    if not attempts:
        return
    with SessionLocal() as session:
        session.add_all([
            RevalidationHistory(**{
                **attempt,
                "discrepancies_before": _json_safe(attempt.get("discrepancies_before")),
                "discrepancies_after": _json_safe(attempt.get("discrepancies_after")),
            })
            for attempt in attempts
        ])
        session.commit()


def count_revalidation_runs(invoice_id: str) -> int:
    """Number of distinct /revalidate runs already recorded for the invoice."""
    with SessionLocal() as session:
        return session.execute(
            select(func.count(func.distinct(RevalidationHistory.run_id))).where(
                RevalidationHistory.invoice_id == invoice_id
            )
        ).scalar_one()


def set_recommendation(invoice_id: str, recommendation: str) -> None:
    with SessionLocal() as session, session.begin():
        session.execute(
            update(InvoiceAudit).where(InvoiceAudit.invoice_id == invoice_id).values(recommendation=recommendation)
        )


def get_revalidation_history(invoice_id: str) -> list[dict]:
    with SessionLocal() as session:
        rows = session.execute(
            select(RevalidationHistory)
            .where(RevalidationHistory.invoice_id == invoice_id)
            .order_by(RevalidationHistory.created_at.desc(), RevalidationHistory.iteration.desc())
        ).scalars().all()
        return [_row_to_dict(r) for r in rows]


def insert_human_feedback(
    invoice_id: str, field_name: str, original_value: str | None, corrected_value: str, corrected_by: str
) -> None:
    with SessionLocal() as session:
        session.add(
            HumanFeedback(
                invoice_id=invoice_id,
                field_name=field_name,
                original_value=original_value,
                corrected_value=corrected_value,
                corrected_by=corrected_by,
            )
        )
        session.commit()


def insert_failed_invoice(file_path: str, checksum: str, error: str) -> None:
    """Record a file that failed processing so it isn't silently dropped or retried forever."""
    stmt = pg_insert(InvoiceAudit.__table__).values(
        invoice_id=str(uuid.uuid4()),
        file_path=file_path,
        file_checksum=checksum,
        validation_status="failed",
        recommendation="manual review",
        extracted_raw={"error": error},
    )
    stmt = stmt.on_conflict_do_nothing(index_elements=[InvoiceAudit.__table__.c.file_checksum])
    with SessionLocal() as session:
        session.execute(stmt)
        session.commit()


def get_invoice_by_number(invoice_number: str) -> dict | None:
    num = (invoice_number or "").strip()
    with SessionLocal() as session:
        obj = session.execute(
            select(InvoiceAudit).where(func.lower(InvoiceAudit.invoice_number) == num.lower())
        ).scalar_one_or_none()
        if not obj:
            try:
                u = uuid.UUID(num)
                obj = session.execute(
                    select(InvoiceAudit).where(InvoiceAudit.invoice_id == u)
                ).scalar_one_or_none()
            except (ValueError, AttributeError):
                pass
        return _row_to_dict(obj) if obj else None


QUERY_TEXT_FIELDS = (
    "invoice_id",
    "invoice_number",
    "vendor_name",
    "po_number",
    "currency",
    "source_language",
    "validation_status",
    "recommendation",
)
QUERY_NUMBER_FIELDS = ("total_amount",)
QUERY_DATE_FIELDS = ("invoice_date",)
QUERY_LIST_COLUMNS = (
    "invoice_id",
    "invoice_number",
    "vendor_name",
    "po_number",
    "invoice_date",
    "currency",
    "total_amount",
    "validation_status",
    "recommendation",
)
QUERY_AGGREGATES = ("list", "count", "sum", "avg", "min", "max")
QUERY_OPERATORS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "lte": operator.le, "gt": operator.gt, "gte": operator.ge}
QUERY_MAX_ROWS = 200
QUERY_MAX_GROUPS = 100


def _field_kind(field: str) -> str:
    if field in QUERY_TEXT_FIELDS:
        return "text"
    if field in QUERY_NUMBER_FIELDS:
        return "number"
    if field in QUERY_DATE_FIELDS:
        return "date"
    allowed = QUERY_TEXT_FIELDS + QUERY_NUMBER_FIELDS + QUERY_DATE_FIELDS
    raise ValueError(f"unknown field {field!r}; allowed fields: {', '.join(allowed)}")


def _coerce_filter_value(field: str, kind: str, value):
    try:
        if kind == "text":
            return str(value).lower()
        if kind == "number":
            return Decimal(str(value))
        return date.fromisoformat(str(value).strip())
    except (ValueError, ArithmeticError):
        raise ValueError(f"invalid value {value!r} for field {field!r}")


_RECOMMENDATION_ALIASES = {
    "auto approved": "approve",
    "auto_approved": "approve",
    "auto-approved": "approve",
    "auto approve": "approve",
    "auto_approve": "approve",
    "approved": "approve",
    "approve": "approve",
    "rejected": "reject",
    "reject": "reject",
    "manual_review": "manual review",
    "manual-review": "manual review",
    "manual review": "manual review",
}
_VALIDATION_STATUS_ALIASES = {"clean", "flagged", "failed"}


def _normalize_filter_field_and_value(field: str, value: Any) -> tuple[str, Any]:
    """Defensively map common LLM synonyms and cross-field confusions between validation_status and recommendation."""
    if field == "validation_status" and isinstance(value, str):
        v_lower = value.strip().lower()
        if v_lower not in _VALIDATION_STATUS_ALIASES and v_lower in _RECOMMENDATION_ALIASES:
            return "recommendation", _RECOMMENDATION_ALIASES[v_lower]
    if field == "recommendation":
        if isinstance(value, str):
            v_lower = value.strip().lower()
            return field, _RECOMMENDATION_ALIASES.get(v_lower, value)
        if isinstance(value, list):
            return field, [_RECOMMENDATION_ALIASES.get(str(v).strip().lower(), v) for v in value]
    return field, value


def _filter_clause(filt: dict):
    field, op, value = filt.get("field"), filt.get("op") or "eq", filt.get("value")
    field, value = _normalize_filter_field_and_value(field, value)
    kind = _field_kind(field)
    column = getattr(InvoiceAudit, field)
    if op == "contains":
        if kind != "text":
            raise ValueError(f"'contains' only applies to text fields, not {field!r}")
        return column.icontains(str(value), autoescape=True)
    lhs = func.lower(column) if kind == "text" else column
    if op == "in":
        if not isinstance(value, list) or not value:
            raise ValueError("'in' needs a non-empty list of values")
        return lhs.in_([_coerce_filter_value(field, kind, v) for v in value])
    if op not in QUERY_OPERATORS:
        raise ValueError(f"unknown op {op!r}; allowed: {', '.join([*QUERY_OPERATORS, 'in', 'contains'])}")
    return QUERY_OPERATORS[op](lhs, _coerce_filter_value(field, kind, value))


def query_invoices(
    filters: list[dict] | None = None,
    aggregate: str = "list",
    metric_field: str | None = None,
    group_by: str | None = None,
    include_failed: bool = False,
    limit: int = 50,
) -> dict:
    """Structured query over audit.invoice_audit. Filters are ANDed. Rows with validation_status 'failed'
    (files that could not be processed) are excluded unless include_failed is set or a filter names
    validation_status itself. Raises ValueError for unknown fields, operators or aggregates."""
    if aggregate not in QUERY_AGGREGATES:
        raise ValueError(f"unknown aggregate {aggregate!r}; allowed: {', '.join(QUERY_AGGREGATES)}")
    filters = list(filters or [])
    conditions = [_filter_clause(f) for f in filters]
    failed_rows_included = include_failed or any(f.get("field") == "validation_status" for f in filters)
    if not failed_rows_included:
        conditions.append(InvoiceAudit.validation_status.is_distinct_from("failed"))

    with SessionLocal() as session:
        if aggregate == "list":
            limit = max(1, min(int(limit), QUERY_MAX_ROWS))
            total = session.execute(
                select(func.count()).select_from(InvoiceAudit.__table__).where(*conditions)
            ).scalar()
            columns = [getattr(InvoiceAudit, c) for c in QUERY_LIST_COLUMNS]
            rows = session.execute(
                select(*columns)
                .where(*conditions)
                .order_by(InvoiceAudit.invoice_date.desc().nulls_last(), InvoiceAudit.invoice_number)
                .limit(limit)
            ).mappings().all()
            return {
                "rows": _json_safe([dict(r) for r in rows]),
                "total_matching": total,
                "returned": len(rows),
                "truncated": total > len(rows),
                "failed_rows_included": failed_rows_included,
            }

        if aggregate == "count":
            agg_expr = func.count()
        else:
            if not metric_field:
                raise ValueError(f"aggregate {aggregate!r} needs metric_field")
            kind = _field_kind(metric_field)
            if aggregate in ("sum", "avg") and kind != "number":
                raise ValueError(f"{aggregate!r} needs a numeric metric_field (total_amount)")
            if aggregate in ("min", "max") and kind == "text":
                raise ValueError(f"{aggregate!r} needs a numeric or date metric_field")
            agg_func = {"sum": func.sum, "avg": func.avg, "min": func.min, "max": func.max}[aggregate]
            agg_expr = agg_func(getattr(InvoiceAudit, metric_field))

        base = {"aggregate": aggregate, "metric_field": metric_field, "failed_rows_included": failed_rows_included}
        if group_by:
            _field_kind(group_by)
            group_col = getattr(InvoiceAudit, group_by)
            rows = session.execute(
                select(group_col, agg_expr)
                .where(*conditions)
                .group_by(group_col)
                .order_by(agg_expr.desc())
                .limit(QUERY_MAX_GROUPS)
            ).all()
            return {**base, "group_by": group_by, "groups": _json_safe([{"group": k, "value": v} for k, v in rows])}

        value = session.execute(select(agg_expr).where(*conditions)).scalar()
        return {**base, "value": _json_safe(value)}


def load_state_for_revalidation(invoice_id: str) -> dict:
    with SessionLocal() as session:
        invoice_obj = session.get(InvoiceAudit, invoice_id)
        if invoice_obj is None:
            raise ValueError(f"Invoice {invoice_id} not found")
        invoice = _row_to_dict(invoice_obj)

        line_item_objs = session.execute(
            select(InvoiceLineItem)
            .where(InvoiceLineItem.invoice_id == invoice_id)
            .order_by(InvoiceLineItem.line_number)
        ).scalars().all()
        line_items = [_coerce_decimals(_row_to_dict(li)) for li in line_item_objs]

        feedback_objs = session.execute(
            select(HumanFeedback)
            .where(HumanFeedback.invoice_id == invoice_id)
            .order_by(HumanFeedback.corrected_at)
        ).scalars().all()
        feedback = [_row_to_dict(fb) for fb in feedback_objs]

    fields = dict(invoice.get("extracted_raw") or {})
    fields.setdefault("invoice_number", invoice["invoice_number"])
    fields.setdefault("vendor_name", invoice["vendor_name"])
    fields.setdefault("po_number", invoice["po_number"])
    fields.setdefault("currency", invoice["currency"])
    fields.setdefault("total_amount", invoice["total_amount"])

    for fb in feedback:
        fields[fb["field_name"]] = _cast_feedback_value(fb["field_name"], fb["corrected_value"])

    fields = _coerce_decimals(fields)

    return {
        "invoice_id": invoice_id,
        "file_path": invoice["file_path"],
        "file_checksum": invoice["file_checksum"],
        "skip": False,
        "extraction_method": invoice["extraction_method"],
        "extracted_fields": fields,
        "line_items": line_items,
        "missing_fields": [],
        "raw_extracted_text": invoice["raw_extracted_text"],
        "translated_text": invoice["translated_text"],
        "source_language": invoice["source_language"],
        "translation_confidence": _coerce_decimals(invoice["translation_confidence"]),
        "discrepancies": [],
        "validation_status": invoice["validation_status"],
        "recommendation": invoice["recommendation"],
        "report_summary": None,
    }