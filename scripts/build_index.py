"""Parse manifest documents, tokenize with BGE-M3 and persist local indexes."""
import argparse
import json
from pathlib import Path

from scripts.download_data import sha256
from src.ingest import chunk_text, parse_document
from src.retriever import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    args = parser.parse_args()
    import yaml
    from transformers import AutoTokenizer
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(config["raw_dir"])
    manifest = root / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("Run python -m scripts.download_data first")
    tokenizer = AutoTokenizer.from_pretrained(config["embedding_model"], trust_remote_code=False)
    chunks = {}
    for record in json.loads(manifest.read_text(encoding="utf-8")).values():
        path = (root / record["local_path"]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != record["sha256"]:
            raise ValueError("Invalid source path or SHA-256 mismatch")
        for page, text in parse_document(path):
            for c in chunk_text(text, tokenizer, {**record, "page_number": page},
                                config["chunk_size"], config["chunk_overlap"]):
                chunks[c["chunk_id"]] = c
    build_index(list(chunks.values()), config)
    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()
