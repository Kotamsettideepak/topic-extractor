# topic-extractor

Standalone extractor service for topic files.  
This service calls Unstructured.io and returns chunks using `chunking_strategy=by_title`.

## Setup

1. Set env in `.env`:
   - `UNSTRUCTURED_API_KEY=<your-key>`
   - `UNSTRUCTURED_API_URL=https://api.unstructuredapp.io/general/v0/general`

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Local file-path mode (prints chunked data)

Run from `topic-extractor` directory:
```bash
python main.py --file-path "relative/or/absolute/path/to/file.pdf" --title "Your Topic"
```

This reads the file path from the same repo (or absolute path), sends it to Unstructured, and prints JSON chunk output in terminal.

Optional args:
- `--max-characters` (default `1600`)
- `--new-after-n-chars` (default `1400`)
- `--overlap` (default `120`)

## API mode (optional)

Run FastAPI:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8095 --reload
   ```

## API

### `GET /health`
Returns service health.

### `POST /extract/chunks`
Multipart form request:
- `file` (required): topic file (PDF, DOCX, etc.)
- `title` (optional): topic title to attach as metadata filename
- `max_characters` (optional, default: `1600`)
- `new_after_n_chars` (optional, default: `1400`)
- `overlap` (optional, default: `120`)

Response:
- `title`
- `file_name`
- `chunking_strategy`
- `total_chunks`
- `chunks[]` with `text`, `type`, `page_number`, and metadata fields.
