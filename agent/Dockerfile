# Pinned minor version; never use the `latest` tag.
FROM python:3.11-slim-bookworm

WORKDIR /app

# Tesseract + language packs for OCR fallback, Poppler for PDF rendering,
# curl for the compose-level healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa tesseract-ocr-deu \
        poppler-utils curl \
    && rm -rf /var/lib/apt/lists/*

# uv instead of pip: pip's resolver backtracks for hours on this dependency set (google-adk + llm-guard).
RUN pip install --no-cache-dir uv==0.13.9

# CPU-only torch for llm-guard; the default wheel pulls ~5 GB of unused CUDA libraries.
# Kept above the requirements copy so editing requirements.txt doesn't re-download it.
RUN uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu

# Installed before copying source so code changes do not reinstall dependencies.
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# Offline RAGAS eval lives in its own venv (it pins older langchain than the app); built in the image so it survives container recreation.
COPY rag/eval/requirements.txt rag/eval/requirements.txt
RUN python -m venv --system-site-packages /home/appuser/ragas-venv \
    && /home/appuser/ragas-venv/bin/pip install --no-cache-dir -r rag/eval/requirements.txt

COPY . .

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]