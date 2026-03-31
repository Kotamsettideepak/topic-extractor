import hashlib
import re
import unicodedata


_UNICODE_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def normalize_unicode(text: str) -> str:
    if not text:
        return ""
    normalized = text.translate(_UNICODE_PUNCT_MAP)
    normalized = unicodedata.normalize("NFKD", normalized)
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    return normalized


def clean_text(text: str) -> str:
    if not text:
        return ""
    cleaned = normalize_unicode(text)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"<!--\s*formula-not-decoded\s*-->", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--\s*image\s*-->", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\b\d+/\d+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def is_section_header(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if text.startswith("#"):
        return True
    if len(text) <= 90 and text.endswith(":"):
        return True
    if len(text) <= 70 and text.isupper() and any(ch.isalpha() for ch in text):
        return True
    return False


def extract_sections(markdown: str) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_title = ""
    buffer: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if is_section_header(line):
            body = clean_text("\n".join(buffer))
            if body:
                sections.append({"title": current_title, "text": body})
            current_title = re.sub(r"^#+", "", line).strip(": ").strip()
            buffer = []
            continue
        buffer.append(raw_line)

    body = clean_text("\n".join(buffer))
    if body:
        sections.append({"title": current_title, "text": body})
    return sections


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [clean_text(p) for p in parts if clean_text(p)]


def dedup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def strict_dedup_key(text: str) -> str:
    normalized = clean_text(text).lower()
    normalized = re.sub(r"[^a-z0-9]+", "", normalized)
    return normalized


def unique_hash(text: str) -> str:
    strict = strict_dedup_key(text)
    if not strict:
        strict = dedup_key(text)
    return hashlib.sha256(strict.encode("utf-8")).hexdigest()


def truncate_text(text: str, limit: int) -> str:
    cleaned = clean_text(text)
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3].rstrip() + "..."
