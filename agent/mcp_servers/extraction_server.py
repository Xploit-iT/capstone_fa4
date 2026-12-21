"""extraction-mcp: document text extraction (pdfplumber / python-docx / Tesseract OCR) and LLM field parsing.

Tools:
  extract_document_text(file_path) -> {"raw_text", "extraction_method"}
  parse_invoice_fields(raw_text)   -> {"extracted_fields", "line_items"}
"""

import json
import os
from pathlib import Path

import pdfplumber
import pytesseract
from docx import Document
from mcp.server.fastmcp.exceptions import ToolError
from pdf2image import convert_from_path
from PIL import Image

from config import load_rules
from llm import llm
from logging_setup import get_logger
from mcp_servers.common import build_server, log_tool_errors
from services import cache

logger = get_logger(__name__)

OCR_LANGUAGES = "eng+spa+deu"
ALLOWED_DIR = Path(os.environ.get("EXTRACTION_ALLOWED_DIR", os.environ.get("INCOMING_DIR", "/app/data/incoming")))

STRUCTURE_PROMPT_HEADER = """Extract structured fields from the invoice text below. Return ONLY valid JSON
(no markdown fences, no commentary) matching exactly this shape:

{
  "invoice_number": <string or null>,
  "po_number": <string or null>,
  "vendor_name": <string or null>,
  "invoice_date": <string or null>,
  "currency": <3-letter ISO code string or null>,
  "total_amount": <number or null>,
  "tax_amount": <number or null>,
  "tax_rate": <number or null>,
  "line_items": [
    {"item_code": <string>, "description": <string>, "quantity": <number>, "unit_price": <number>, "line_total": <number>}
  ]
}

Only use values explicitly present in the text below. Never invent a value: use null
(or omit an item from line_items) when it is not present. Do not reformat invoice_date;
return it exactly as written in the text. tax_amount is the currency value of the tax
(e.g. "147.00"); tax_rate is the percentage (e.g. a line reading "Tax (10%): 147.00"
means tax_rate=10 and tax_amount=147.00) -- never put the percentage number into
tax_amount or the currency amount into tax_rate.

Text:
"""

mcp = build_server("extraction-mcp", "EXTRACTION_MCP_PORT", 8022)


def _resolve_allowed(file_path: str) -> Path:
    # The server is network-reachable; only read files from the (read-only) incoming mount.
    path = Path(file_path).resolve()
    allowed = ALLOWED_DIR.resolve()
    if path != allowed and allowed not in path.parents:
        raise ToolError(f"file_path must be inside {allowed}")
    if not path.is_file():
        raise ToolError(f"File not found: {file_path}")
    return path


def _ocr_images(images) -> str:
    return "\n".join(pytesseract.image_to_string(img, lang=OCR_LANGUAGES) for img in images)


def _extract_pdf(path: Path) -> tuple[str, str]:
    with pdfplumber.open(path) as pdf:
        text = "\n".join(t for t in (page.extract_text() for page in pdf.pages) if t)
    if text.strip():
        return text, "pdfplumber"
    # Scanned PDF with no embedded text layer: OCR the rendered pages.
    return _ocr_images(convert_from_path(str(path))), "ocr"


def _extract_docx(path: Path) -> tuple[str, str]:
    return "\n".join(p.text for p in Document(str(path)).paragraphs), "python-docx"


def _extract_png(path: Path) -> tuple[str, str]:
    return _ocr_images([Image.open(path)]), "ocr"


_EXTRACTORS = {".pdf": _extract_pdf, ".docx": _extract_docx, ".png": _extract_png}


@mcp.tool()
def extract_document_text(file_path: str) -> dict:
    """Extract text from a PDF, DOCX or PNG invoice. Scanned PDFs and PNGs fall back to Tesseract OCR
    (eng+spa+deu). Returns {"raw_text": str, "extraction_method": "pdfplumber" | "ocr" | "python-docx"}."""
    with log_tool_errors("extract_document_text", file_path=file_path):
        path = _resolve_allowed(file_path)
        extractor = _EXTRACTORS.get(path.suffix.lower())
        if extractor is None:
            raise ToolError(f"Unsupported file type: {file_path}")
        text, method = extractor(path)
    logger.info(
        "tool=extract_document_text file_path=%s -> %d chars via %s", file_path, len(text), method
    )
    return {"raw_text": text, "extraction_method": method}


def _parse_llm_json(content: str) -> dict:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    return json.loads(cleaned)


@mcp.tool()
def parse_invoice_fields(raw_text: str) -> dict:
    """Parse invoice text into structured fields with the Bedrock Converse LLM.
    Returns {"extracted_fields": dict, "line_items": list[dict]}."""
    with log_tool_errors("parse_invoice_fields", raw_text=raw_text):
        content = cache.cached_llm_invoke(llm, STRUCTURE_PROMPT_HEADER + raw_text)
        try:
            data = _parse_llm_json(content)
        except json.JSONDecodeError as exc:
            raise ToolError(f"LLM did not return valid JSON: {exc}") from exc

        raw_items = data.pop("line_items", None) or []
        fields = {k: v for k, v in data.items() if v is not None}

        for key in ("total_amount", "tax_amount", "tax_rate"):
            if key in fields:
                fields[key] = float(fields[key])

        # No 3-letter ISO code returned: fall back to a currency symbol scan.
        if "currency" not in fields:
            for symbol, iso_code in load_rules().get("currency_symbol_map", {}).items():
                if symbol in raw_text:
                    fields["currency"] = iso_code
                    break

        line_items = [
            {
                "item_code": item.get("item_code"),
                "description": item.get("description"),
                "quantity": float(item["quantity"]),
                "unit_price": float(item["unit_price"]),
                "line_total": float(item["line_total"]),
            }
            for item in raw_items
            if item.get("quantity") is not None
            and item.get("unit_price") is not None
            and item.get("line_total") is not None
        ]

    logger.info(
        "tool=parse_invoice_fields raw_text=<%d chars> -> %d field(s), %d line item(s)",
        len(raw_text), len(fields), len(line_items),
    )
    return {"extracted_fields": fields, "line_items": line_items}


if __name__ == "__main__":
    mcp.run(transport="sse")
