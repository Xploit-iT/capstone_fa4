import operator
from typing import Any, Annotated, Dict, List, Optional, TypedDict

class State(TypedDict):
    file_path: str
    file_checksum: Optional[str]
    invoice_id: str
    skip: Optional[bool]
    extraction_method: Optional[str]
    raw_extracted_text: Optional[str]
    extracted_fields: Optional[Dict[str, Any]]
    line_items: Optional[List[Dict[str, Any]]]
    missing_fields: Optional[List[str]]
    source_language: Optional[str]
    translated_text: Optional[str]
    translation_confidence: Optional[float]
    discrepancies: Optional[List[Dict[str, Any]]]
    validation_status: Optional[str]
    recommendation: Optional[str]
    report_summary: Optional[str]
