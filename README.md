# topic-extractor

Standalone Docling-based extractor for topic PDFs.

## Install

```bash
pip install -r requirements.txt
```

## Run Extractor Service (Any Port)

Start directly:

```bash
python main.py
```

This reads `.env` values:
- `TOPIC_EXTRACTOR_HOST`
- `TOPIC_EXTRACTOR_PORT`
- `TOPIC_EXTRACTOR_RELOAD`
- `RAG_BACKEND_CALLBACK_BASE_URL` (for async topic job callbacks)
- `TOPIC_INGEST_INTERNAL_TOKEN` (optional shared secret)
- `TOPIC_PUSH_BATCH_SIZE` (default `64`)
- `TOPIC_PUSH_MAX_RETRIES` (default `3`)
- `TOPIC_PUSH_RETRY_DELAY_SEC` (default `5`)
- `GEMINI_API_KEY` (optional; enables image-to-text context while chunking)
- `GEMINI_VISION_MODEL` (optional; default `gemini-2.0-flash`)
- `TOPIC_IMAGE_MAX_PER_WINDOW` (optional; default `2`)
- `TOPIC_IMAGE_CONTEXT_MAX_CHARS` (optional; default `240`)
- `DOCLING_ENABLE_PICTURE_IMAGES` (optional; default `true`)
- `DOCLING_ENABLE_PICTURE_DESCRIPTION` (optional; default `true`)
- `DOCLING_ENABLE_PICTURE_CLASSIFICATION` (optional; default `true`)
- `DOCLING_DISABLE_HEAVY_IMAGE_ENRICHMENT_FOR_LARGE_PDF` (optional; default `true`)
- `DOCLING_LARGE_PDF_PAGE_THRESHOLD` (optional; default `600`)

You can still run via uvicorn manually:

Use any free port by changing `--port`:

```bash
uvicorn main:app --host 0.0.0.0 --port 8095 --reload
```

Examples:

```bash
uvicorn main:app --host 0.0.0.0 --port 9000 --reload
uvicorn main:app --host 0.0.0.0 --port 7070 --reload
```

If you change the port, set `TOPIC_EXTRACTOR_BASE_URL` in `rag-backend/.env` to match.

## Local CLI Mode

```bash
python main.py --file-path "java.pdf" --title "java" --output-file "output.json"
```

Push directly into rag-backend:

```bash
python main.py --file-path "java.pdf" --topic-name "Java" --test-mode false
```

Optional tuning:

```bash
python main.py --file-path "java.pdf" --title "java" --output-file "output.json" --max-chars 1200 --overlap-paragraphs 1 --pages-per-batch 5 --page-overlap 1
```

## API

### `POST /extract/chunks`
Multipart fields:
- `file` (required)
- `title` (optional)
- `max_chars` (optional, default `1200`)
- `overlap_paragraphs` (optional, default `1`)
- `pages_per_batch` (optional, default `5`)
- `page_overlap` (optional, default `1`)

Returns JSON with:
- `chunking_strategy`
- `windowing`
- `total_chunks`
- `chunks[]` (text + section_title + page metadata)

### `POST /jobs/start` (async push mode)
Multipart fields:
- `file` (required)
- `job_id` (required)
- `topic_id` (required)
- `file_id` (optional)
- `title` (optional)
- `max_chars` (optional, default `1200`)
- `overlap_paragraphs` (optional, default `1`)
- `pages_per_batch` (optional, default `5`)
- `page_overlap` (optional, default `1`)

Behavior:
- returns quickly with `202 Accepted`
- runs extraction in background
- pushes callbacks to rag-backend:
  - `/internal/topic-jobs/start`
  - `/internal/topic-jobs/chunks` (batched)
  - `/internal/topic-jobs/chunk-failures`
  - `/internal/topic-jobs/complete`
