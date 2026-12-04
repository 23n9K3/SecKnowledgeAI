"""Page-preserving parsing and tokenizer-based overlapping windows."""
import hashlib
import re
from pathlib import Path
from typing import Any


def clean_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\x00", "")).strip()


def parse_document(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() == ".pdf":
        import fitz
        with fitz.open(path) as doc:
            return [(i + 1, clean_text(p.get_text())) for i, p in enumerate(doc)]
    if path.suffix.lower() == ".txt":
        return [(i + 1, clean_text(t)) for i, t in enumerate(
            path.read_text(encoding="utf-8").split("\f"))]
    raise ValueError(f"Unsupported file: {path.name}")


def chunk_text(text: str, tokenizer: Any, metadata: dict, size: int = 512,
               overlap: int = 64) -> list[dict]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    ids = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for start in range(0, len(ids), size - overlap):
        window = ids[start:start + size]
        content = tokenizer.decode(window, skip_special_tokens=True)
        identity = f"{metadata['doc_id']}:{metadata['page_number']}:{start}:{content}"
        chunks.append({**metadata, "chunk_id": hashlib.sha256(identity.encode()).hexdigest(),
                       "text": content, "token_count": len(window)})
        if start + size >= len(ids):
            break
    return chunks
