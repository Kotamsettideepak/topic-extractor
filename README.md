# topic-extractor

Standalone Docling-based extractor for topic PDFs.

## Install

```bash
pip install -r requirements.txt
```

## Run Extractor Service (Any Port)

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
