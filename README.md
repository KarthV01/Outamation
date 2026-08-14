# Mortgage Document Intelligence

Local, command-line pipeline for **mortgage PDF processing, OCR, retrieval, RAG question answering, structured field extraction, and evaluation**. This repository is an implementation of the core concepts and deliverables from an AI-powered mortgage document intelligence externship (Outamation). It is a portfolio / research-style project: it runs on a laptop from the terminal and does not include a web app, API server, authentication, Docker, or cloud deployment.

The code is written to actually run. It does not claim production traffic, user counts, latency SLAs, or benchmark scores that were not measured on your machine against your files.

## Problem

Mortgage files are long, mixed-format PDFs. A single closing package can exceed 200 pages and mix digitally generated pages (term sheets, closing disclosures) with scanned images (signed addenda, recorded instruments). Analysts still need to:

- pull usable text from both kinds of pages
- search the packet semantically
- answer questions with page citations
- extract a small set of fields into JSON
- measure whether retrieval and answers are pointing at the right pages

Doing that by hand does not scale. Blindly OCRing every page is slow and adds recognition errors to pages that already have a text layer. This project routes each page to native extraction or OCR, then builds a persistent FAISS index for retrieval-augmented generation.

## Architecture

The pipeline is a sequence of Python modules, not a service mesh.

1. **PDF parser** — PyMuPDF native text, pdfplumber as a second native pass, usability heuristic, page-by-page rendering
2. **OCR** — PaddleOCR by default for image pages; Tesseract as fallback and as a benchmark peer
3. **Preprocessing** — whitespace / Unicode cleanup; optional OpenCV grayscale, thresholding, upscaling
4. **Chunking** — overlapping windows with document and page metadata
5. **Embeddings** — LlamaIndex `HuggingFaceEmbedding` (`all-MiniLM-L6-v2` by default)
6. **Retrieval** — FAISS inner-product index, persisted to disk
7. **RAG / extraction** — Gemini reads retrieved chunks only and returns JSON
8. **Evaluation** — OCR timing and CER, retrieval hit@k, normalized answer match

```mermaid
flowchart TD
    A[PDF input] --> B{Usable native text on this page?}
    B -->|yes| C[PyMuPDF / pdfplumber text]
    B -->|no| D[Render page to image]
    D --> E[OpenCV / Pillow preprocess]
    E --> F[OCR: PaddleOCR preferred]
    C --> G[Normalize text + page metadata]
    F --> G
    G --> H[JSON of pages]
    G --> I[Chunk with overlap]
    I --> J[LlamaIndex HuggingFace embeddings]
    J --> K[FAISS index on disk]
    K --> L[search query top-k]
    L --> M[Gemini RAG answer or field JSON]
    L --> N[Retrieval / answer evaluation]
    F --> O[Optional OCR engine comparison]
```

## Tech stack

| Area | Library |
| --- | --- |
| Native PDF text | PyMuPDF, pdfplumber |
| Images | Pillow, OpenCV |
| OCR | PaddleOCR (pipeline default), Tesseract |
| Embeddings | LlamaIndex HuggingFace embedding wrapper |
| Vector search | FAISS |
| Answers / extraction | Gemini API (`google-genai`) |
| Evaluation tables | pandas, NumPy |
| CLI | argparse |

No web framework, database, or queue is required.

## How native-text vs OCR routing works

For each page:

1. Extract text with PyMuPDF (`page.get_text("text")`).
2. If that text looks thin or garbled, try pdfplumber (plain text plus a simple table dump).
3. Mark the page as **native** when the better of those two strings passes `is_native_text_usable`:
   - enough characters
   - reasonable alphanumeric ratio
   - not dominated by `(cid:N)` font junk
   - at least some letters (not just page numbers / separators)
4. Otherwise render the page at 200 DPI and run **one** OCR engine (PaddleOCR by default, Tesseract if PaddleOCR is missing).
5. Store `filename`, `page`, `method`, `text`, and OCR bounding boxes when the engine provides them.

The normal pipeline does **not** run Tesseract and PaddleOCR on every page. Dual-engine comparison lives in `scripts/run_benchmarks.py` and `experiments/ocr_comparison.ipynb`.

Pages are processed one at a time so a 200+ page file does not need every raster in memory at once.

## Why native extraction is preferred before OCR

Native text is the PDF’s own character stream. It is typically faster than OCR, preserves digits and punctuation more faithfully, and does not depend on render DPI or camera noise. OCR is a recovery tool for scans and image-only pages. Using it on digital pages adds latency and can corrupt loan amounts, rates, and names — the fields this project exists to retrieve.

## How Tesseract and PaddleOCR are compared

`scripts/run_benchmarks.py` loads sample page images (plus optional ground-truth strings) and runs each available engine independently. For every image/engine pair it records:

- wall-clock seconds
- extracted text length
- character error rate (Levenshtein distance / ground-truth length) when ground truth is present
- a clear error string if the engine is not installed

Results are written under `data/output/benchmarks/` as JSON and CSV. Those files are measurements of the run you just performed, not advertised accuracy.

PaddleOCR is the preferred production-style engine because it tends to handle document layouts better than stock Tesseract; Tesseract remains useful as a lighter fallback and as a baseline. The project does not assume either engine is installed: missing Tesseract or PaddleOCR is explained instead of crashing the whole pipeline. Native-text pages still process if OCR is absent; scanned pages are recorded with a warning.

## Chunking and embeddings

`src/chunking.py` concatenates non-empty pages into a character stream, then cuts overlapping windows (default 1000 characters, 200 overlap), snapping to whitespace when possible. Each chunk is:

```python
{
    "text": "...",
    "document": "sample_mortgage.pdf",
    "page_start": 10,
    "page_end": 11,
    "chunk_id": "chunk_31"
}
```

Embeddings are produced by LlamaIndex’s HuggingFace wrapper around `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized). The first run downloads model weights. Indexing does **not** require a Gemini key; only answer generation and field extraction do.

## FAISS retrieval

Chunks are stored in an `IndexFlatIP` FAISS index (inner product on normalized vectors ≈ cosine similarity). `DocumentIndex.search(query, top_k=5)` embeds the query with the same model and returns:

- chunk text
- similarity score
- filename
- page_start / page_end
- chunk_id

The index is written to `data/output/indexes/<pdf_stem>/` (`index.faiss`, `chunks.json`, `index_meta.json`) so questions do not re-parse the PDF.

## RAG question answering

`answer_question(question, top_k=5)`:

1. retrieves the top-k chunks
2. labels each block with `chunk_id` and page numbers
3. sends question + context to Gemini
4. instructs the model not to use information outside that context
5. parses a JSON answer plus the chunk ids it used
6. maps those ids back to source pages

If `GEMINI_API_KEY` is missing, the CLI prints how to set it and still shows retrieved excerpts.

## Structured field extraction

`extract_fields` fills a known schema (borrower, property, loan amount, rate, term, lender, closing date by default). It retrieves passages for those field names, asks Gemini to populate each key, and returns:

```json
{
  "loan_amount": {
    "value": "$425,000",
    "page": 1,
    "chunk_id": "chunk_0"
  }
}
```

If a field is not supported by the retrieved text, `value` and `page` are `null`. The extractor does not assume every mortgage PDF contains every field.

## Evaluation methodology

Supply a JSON list such as `data/eval/qa_eval.json`:

```json
[
  {
    "question": "What is the loan amount?",
    "expected_answer": "$425,000",
    "expected_page": 18
  }
]
```

**Retrieval.** For each case, check whether `expected_page` appears in the pages covered by the top-1 / top-3 / top-5 chunks. Report hit rates from that run.

**Answers.** After generation, compare predicted vs expected strings with light normalization (case, commas, `$` / `%`). This is a conservative containment / leading-number check, not a published leaderboard metric.

**OCR.** Optional ground-truth strings yield character error rate on the sample images you provide.

The sample eval files match the fictional PDF generated by `scripts/create_sample_pdf.py`. They are fixtures, not evidence of production quality. If you point the scripts at another packet, the numbers will change.

## Setup

Python 3.10+ recommended. From the repo root:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

Put a Gemini API key in `.env` (`GEMINI_API_KEY=`). Create a key at [Google AI Studio](https://aistudio.google.com/apikey). Never commit `.env`.

### System OCR (optional but needed for scans)

- **Tesseract**: install the engine itself, not only `pytesseract`. On Windows the default path is often `C:\Program Files\Tesseract-OCR\tesseract.exe`. If it is not on `PATH`, set `TESSERACT_CMD` in `.env`.
- **PaddleOCR**: installed via pip (`paddleocr` + `paddlepaddle`). The first call downloads detection/recognition weights. If the wheel fails on your platform, use `--ocr-engine tesseract` or process digital PDFs with native text only.

### Sample document

The repo does not ship a real customer mortgage. Generate a short fictional packet:

```bash
python scripts/create_sample_pdf.py
```

This writes `data/input/sample_mortgage.pdf`, a scanned-page PNG under `data/eval/ocr_samples/`, and `data/eval/ocr_ground_truth.json`.

## Example commands

```bash
python scripts/create_sample_pdf.py
python scripts/process_document.py data/input/sample_mortgage.pdf
python scripts/ask_document.py "What is the principal loan amount?"
python scripts/ask_document.py --extract
python scripts/run_benchmarks.py
pytest
```

Process your own file the same way:

```bash
python scripts/process_document.py path/to/closing_package.pdf --ocr-engine auto
python scripts/ask_document.py "What is the interest rate?" --index-dir data/output/indexes/closing_package
```

`process_document.py` will spend most of its time on OCR (scanned pages) and on embedding chunks. Digital-only PDFs are much faster.

## Example JSON output

Processed pages (`data/output/processed/sample_mortgage.pdf` → `sample_mortgage.json`):

```json
{
  "document": "sample_mortgage.pdf",
  "pages": [
    {
      "page": 1,
      "method": "native",
      "text": "Lender: Summit National Mortgage, LLC\nPrincipal Loan Amount: $425,000\n..."
    },
    {
      "page": 6,
      "method": "paddleocr",
      "text": "OCCUPANCY AND PREPAYMENT ADDENDUM..."
    }
  ]
}
```

Question answering:

```json
{
  "question": "What is the principal loan amount?",
  "answer": "$425,000",
  "sources": [
    {
      "page": 1,
      "chunk_id": "chunk_0"
    }
  ]
}
```

The sample packet’s principal amount is `$425,000` on page 1. Real files will differ.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── input/                 # PDFs you provide (plus generated sample)
│   ├── eval/                  # QA fixtures and OCR ground truth
│   └── output/                # processed JSON, FAISS indexes, benchmark files
├── src/
│   ├── pdf_parser.py          # native vs OCR routing
│   ├── ocr.py                 # Tesseract / PaddleOCR
│   ├── preprocessing.py
│   ├── chunking.py
│   ├── embeddings.py          # LlamaIndex HuggingFace embeddings
│   ├── retrieval.py           # FAISS search + persist
│   ├── rag.py
│   ├── extraction.py
│   ├── evaluation.py
│   ├── pipeline.py
│   └── sample_pdf.py          # fictional demo packet
├── scripts/
│   ├── process_document.py
│   ├── ask_document.py
│   ├── run_benchmarks.py
│   └── create_sample_pdf.py
├── experiments/
│   └── ocr_comparison.ipynb
└── tests/
    ├── test_parser.py
    ├── test_chunking.py
    └── test_retrieval.py
```

## Limitations

- OCR quality follows scan quality, DPI, and whether Tesseract or PaddleOCR is installed.
- `all-MiniLM-L6-v2` is a general embedding model, not a mortgage-tuned encoder. Near-duplicate legal boilerplate can outrank a single numeric clause.
- Gemini is instructed to stay inside retrieved context and can still be wrong. Treat answers as assistance, not a closing opinion.
- pdfplumber table handling is a text dump, not full grid reconstruction.
- Evaluation is only as good as the ground-truth JSON you supply. This repo does not publish a hidden accuracy number.
- CPU indexing of very large packets is slow; the design favors correctness and inspectability over throughput.
- **PaddleOCR / PaddlePaddle 3.3 on Windows CPU:** a known oneDNN + PIR bug can crash inference. This project passes `enable_mkldnn=False` when constructing PaddleOCR. If Paddle still fails, Tesseract is the fallback, and digital (native-text) pages still process.

## Future improvements

- Layout-aware models (e.g. forms / key-value detection) instead of page-level OCR text
- Stronger table structure recovery
- Multi-document corpora and cross-file citations
- Domain embedding models or hybrid BM25 + dense retrieval
- Per-field confidence and human review queues
- GPU OCR and batched embedding on large packets

## Tests

```bash
pytest
```

Tests cover native-text heuristics, chunk metadata, and FAISS retrieval on a tiny in-memory embedding (no Gemini call, no model download). They do not mock the production pipeline’s OCR/LLM behavior except where a scanned page must be forced down the OCR path.

## License / data

Use only documents you have a right to process. Do not commit real borrower PDFs, keys, or `.env` files. The bundled sample is explicitly fictional.
