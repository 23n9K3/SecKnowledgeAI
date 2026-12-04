"""Real four-arm generation or four-method retrieval experiments."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from src.dataset import read_jsonl
from src.metrics import citation_validity, exact_match, mrr_at_k, ndcg_at_k, recall_at_k, token_f1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--data", default="data/sample_eval.jsonl")
    parser.add_argument("--adapter", default="outputs/qlora/final")
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--output", default="outputs/evaluation")
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rows = read_jsonl(args.data)
    if not rows:
        raise ValueError("Empty evaluation dataset")
    results = []
    if args.retrieval:
        if any(not r.get("relevant_chunk_ids") for r in rows):
            raise ValueError("Retrieval evaluation requires manually labeled relevant_chunk_ids from this index")
        from src.retriever import Retriever
        from src.reranker import Reranker
        retriever, reranker = Retriever(config), Reranker(config)
        try:
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                for row in rows:
                    start = time.perf_counter()
                    hits = retriever.search(row["question"], "hybrid" if method == "hybrid_rerank" else method)
                    if method == "hybrid_rerank":
                        hits = reranker.rank(row["question"], hits)
                    ids, relevant = [h["chunk_id"] for h in hits], set(row["relevant_chunk_ids"])
                    results.append({"mode": method, "id": row["id"], "latency_s": time.perf_counter()-start,
                        **{f"recall@{k}": recall_at_k(ids, relevant, k) for k in (1, 5, 10)},
                        "mrr@10": mrr_at_k(ids, relevant, 10), "ndcg@10": ndcg_at_k(ids, relevant, 10)})
        finally:
            retriever.close()
    else:
        from scripts.inference import Runner
        # Validate adapter before running any costly arm.
        if not (Path(args.adapter) / "adapter_config.json").is_file():
            raise FileNotFoundError("All four arms require a trained adapter; run training first")
        for mode in ("base", "rag", "qlora", "rag_qlora"):
            from transformers import set_seed
            set_seed(42)
            runner = Runner(config, mode, args.adapter)
            try:
                for row in rows:
                    import torch
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    output = runner.run(row["question"])
                    torch.cuda.synchronize()
                    ids = [c["chunk_id"] for c in output["citations"]]
                    results.append({"mode": mode, "id": row["id"], "answer": output["answer"],
                        "latency_s": time.perf_counter()-start,
                        "exact_match": exact_match(output["answer"], row["reference_answer"]),
                        "token_f1": token_f1(output["answer"], row["reference_answer"]),
                        "citation_validity": citation_validity(ids, set(output["retrieved_ids"])),
                        "structured_output_validity": output["structured_output_valid"]})
            finally:
                runner.close()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    metadata = {"timestamp": datetime.now(timezone.utc).isoformat(), "config": config,
        "dataset_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "seed": 42, "git_commit": commit, "platform": platform.platform(),
        "python": platform.python_version(), "adapter": args.adapter,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "trl")}}
    (output / "results.json").write_text(json.dumps({"metadata": metadata, "results": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
