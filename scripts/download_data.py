"""Download official standards with retry, checksum and provenance manifest."""
import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SOURCES = {
    **{f"fips{n}": {"url": f"https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.{n}.pdf",
        "filename": f"fips{n}.pdf", "title": title, "license": "NIST publication; see document notices"}
       for n, title in [(203, "FIPS 203: ML-KEM"), (204, "FIPS 204: ML-DSA"), (205, "FIPS 205: SLH-DSA")]},
    **{f"rfc{n}": {"url": f"https://www.rfc-editor.org/rfc/rfc{n}.txt",
        "filename": f"rfc{n}.txt", "title": title, "license": "IETF Trust Legal Provisions; see document notices"}
       for n, title in [(8446, "RFC 8446: TLS 1.3"), (9147, "RFC 9147: DTLS 1.3"), (5869, "RFC 5869: HKDF")]}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def download(doc_id: str, root: Path, retries: int = 3, timeout: int = 30) -> dict:
    source = SOURCES[doc_id]
    root.mkdir(parents=True, exist_ok=True)
    path = root / source["filename"]
    manifest = root / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if path.exists():
        if doc_id not in records or records[doc_id]["sha256"] != sha256(path):
            raise ValueError(f"Untracked or modified file {path}; move it aside before downloading")
        return records[doc_id]
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(source["url"], headers={"User-Agent": "SecKnowledgeAI/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as response, partial.open("wb") as out:
                while block := response.read(65536):
                    out.write(block)
            if partial.stat().st_size == 0:
                raise ValueError("Empty document")
            if path.suffix == ".pdf" and not partial.read_bytes().startswith(b"%PDF"):
                raise ValueError("Response is not a PDF")
            partial.replace(path)
            break
        except (OSError, urllib.error.URLError, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    record = {"doc_id": doc_id, "title": source["title"], "source_url": source["url"],
        "license": source["license"], "local_path": path.name, "sha256": sha256(path),
        "downloaded_at": datetime.now(timezone.utc).isoformat()}
    records[doc_id] = record
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    temporary.replace(manifest)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    for doc_id in args.sources:
        print(json.dumps(download(doc_id, Path(args.output))))


if __name__ == "__main__":
    main()
