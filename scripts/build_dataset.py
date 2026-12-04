"""Build group-disjoint datasets from examples or indexed document evidence."""
import argparse
import json
from pathlib import Path

from src.dataset import candidate, read_jsonl, split_groups, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/sample_sft.jsonl")
    parser.add_argument("--chunks", help="Optional index chunks.json; overrides --input")
    parser.add_argument("--teacher", action="store_true", help="Explicit opt-in to external API calls")
    parser.add_argument("--eval", default="data/sample_eval.jsonl")
    parser.add_argument("--output", default="data/generated")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.teacher and not args.chunks:
        parser.error("--teacher requires --chunks")
    rows = [candidate(c, args.teacher) for c in json.loads(Path(args.chunks).read_text(encoding="utf-8"))] if args.chunks else read_jsonl(args.input)
    excluded = {r["source_doc_id"] for r in read_jsonl(args.eval)}
    train, validation = split_groups(rows, seed=args.seed, excluded_docs=excluded)
    for name, data in (("train", train), ("validation", validation)):
        write_jsonl(Path(args.output) / f"{name}.jsonl", data)
    print(json.dumps({"train": len(train), "validation": len(validation), "excluded_docs": sorted(excluded)}))


if __name__ == "__main__":
    main()
