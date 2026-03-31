import base64
import json
import logging
from io import BytesIO

import requests
from pypdf import PdfReader

from .config import (
    GEMINI_API_KEY,
    GEMINI_VISION_MODEL,
    IMAGE_SUMMARY_MAX_CHARS,
    IMAGE_SUMMARY_MAX_IMAGES_PER_WINDOW,
)
from .text_utils import clean_text, truncate_text

logger = logging.getLogger(__name__)


def detect_mime_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if data.startswith(b"RIFF") and b"WEBP" in data[:16]:
        return "image/webp"
    return "application/octet-stream"


def extract_images_from_pdf_bytes(pdf_bytes: bytes, max_images: int) -> list[tuple[bytes, str]]:
    if max_images <= 0:
        return []
    reader = PdfReader(BytesIO(pdf_bytes))
    images: list[tuple[bytes, str]] = []
    for page in reader.pages:
        page_images = getattr(page, "images", None)
        if not page_images:
            continue
        for img in page_images:
            data: bytes | None = None
            mime = ""
            try:
                data = getattr(img, "data", None)
                if data is None and hasattr(img, "image"):
                    pil_image = img.image
                    if pil_image is not None:
                        buffer = BytesIO()
                        pil_image.save(buffer, format="PNG")
                        data = buffer.getvalue()
                        mime = "image/png"
                if data is None:
                    continue
                if not mime:
                    mime = detect_mime_type(data)
                if not mime.startswith("image/"):
                    continue
                images.append((data, mime))
                logger.info("[image] detected image mime=%s size_bytes=%d", mime, len(data))
                if len(images) >= max_images:
                    logger.info("[image] reached image scan limit max_images=%d", max_images)
                    return images
            except Exception:
                continue
    return images


def describe_image_with_gemini(image_bytes: bytes, mime_type: str) -> str:
    if not GEMINI_API_KEY:
        logger.info("[image] Gemini skipped: GEMINI_API_KEY not set")
        return ""
    prompt = (
        "Extract useful textual context from this image in 2-3 concise sentences. "
        "If the image is primarily a table, code snippet, or mathematical formula, "
        "respond exactly with: SKIP_DOCLING_HANDLES_IT"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 220},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_VISION_MODEL}:generateContent?key={GEMINI_API_KEY}"
    logger.info("[image] calling Gemini model=%s mime=%s bytes=%d", GEMINI_VISION_MODEL, mime_type, len(image_bytes))
    try:
        response = requests.post(url, headers={"Content-Type": "application/json"}, data=json.dumps(payload), timeout=90)
    except Exception as exc:
        logger.warning("[image] Gemini call failed: %s", exc)
        return ""
    if response.status_code < 200 or response.status_code >= 300:
        logger.warning("[image] Gemini returned non-2xx status=%d", response.status_code)
        return ""
    try:
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (((candidates[0] or {}).get("content") or {}).get("parts") or [])
        texts = [clean_text((part or {}).get("text", "")) for part in parts if clean_text((part or {}).get("text", ""))]
        answer = clean_text(" ".join(texts))
        if answer.upper() == "SKIP_DOCLING_HANDLES_IT":
            logger.info("[image] Gemini requested skip for table/code/formula style image")
            return ""
        logger.info("[image] Gemini extracted image context chars=%d", len(answer))
        return answer
    except Exception as exc:
        logger.warning("[image] Gemini response parse failed: %s", exc)
        return ""


def summarize_images_for_window(pdf_bytes: bytes) -> str:
    if not GEMINI_API_KEY or IMAGE_SUMMARY_MAX_IMAGES_PER_WINDOW <= 0:
        return ""
    images = extract_images_from_pdf_bytes(pdf_bytes, IMAGE_SUMMARY_MAX_IMAGES_PER_WINDOW)
    if not images:
        logger.info("[image] no images detected for this window")
        return ""
    logger.info("[image] detected %d image(s) for this window; generating context", len(images))
    summaries: list[str] = []
    for image_bytes, mime_type in images:
        summary = describe_image_with_gemini(image_bytes, mime_type)
        if summary:
            summaries.append(summary)
    if not summaries:
        return ""
    combined = " | ".join(dict.fromkeys(summaries))
    return truncate_text(combined, IMAGE_SUMMARY_MAX_CHARS)
