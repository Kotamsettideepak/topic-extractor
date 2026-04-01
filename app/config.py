import os

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

CALLBACK_BASE_URL = os.getenv("RAG_BACKEND_CALLBACK_BASE_URL", "http://127.0.0.1:8080/internal/topic-jobs").rstrip("/")
INTERNAL_TOKEN = os.getenv("TOPIC_INGEST_INTERNAL_TOKEN", "").strip()
PUSH_BATCH_SIZE = int(os.getenv("TOPIC_PUSH_BATCH_SIZE", "64"))
PUSH_MAX_RETRIES = int(os.getenv("TOPIC_PUSH_MAX_RETRIES", "3"))
PUSH_RETRY_DELAY_SEC = float(os.getenv("TOPIC_PUSH_RETRY_DELAY_SEC", "5"))
CALLBACK_TIMEOUT_SEC = float(os.getenv("TOPIC_CALLBACK_TIMEOUT_SEC", "90"))
RAG_BACKEND_BASE_URL = os.getenv("RAG_BACKEND_BASE_URL", "http://127.0.0.1:8080").rstrip("/")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
IMAGE_SUMMARY_MAX_IMAGES_PER_WINDOW = max(0, int(os.getenv("TOPIC_IMAGE_MAX_PER_WINDOW", "2")))
IMAGE_SUMMARY_MAX_CHARS = max(0, int(os.getenv("TOPIC_IMAGE_CONTEXT_MAX_CHARS", "240")))

HOST = os.getenv("TOPIC_EXTRACTOR_HOST", "0.0.0.0")
PORT = int(os.getenv("TOPIC_EXTRACTOR_PORT", "8095"))
DEFAULT_RELOAD = os.getenv("TOPIC_EXTRACTOR_RELOAD", "true").strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


DOCLING_ENABLE_PICTURE_IMAGES = _env_bool("DOCLING_ENABLE_PICTURE_IMAGES", False)
DOCLING_ENABLE_PICTURE_DESCRIPTION = _env_bool("DOCLING_ENABLE_PICTURE_DESCRIPTION", False)
DOCLING_ENABLE_PICTURE_CLASSIFICATION = _env_bool("DOCLING_ENABLE_PICTURE_CLASSIFICATION", False)
DOCLING_DISABLE_HEAVY_IMAGE_ENRICHMENT_FOR_LARGE_PDF = _env_bool("DOCLING_DISABLE_HEAVY_IMAGE_ENRICHMENT_FOR_LARGE_PDF", True)
DOCLING_LARGE_PDF_PAGE_THRESHOLD = max(1, int(os.getenv("DOCLING_LARGE_PDF_PAGE_THRESHOLD", "600")))

# Backward-compatible aliases for older typo usage.
DOCILING_ENABLE_PICTURE_IMAGES = DOCLING_ENABLE_PICTURE_IMAGES
DOCILING_ENABLE_PICTURE_DESCRIPTION = DOCLING_ENABLE_PICTURE_DESCRIPTION
DOCILING_ENABLE_PICTURE_CLASSIFICATION = DOCLING_ENABLE_PICTURE_CLASSIFICATION
