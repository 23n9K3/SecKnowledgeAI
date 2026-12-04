"""BGE dense retrieval, BM25 and reciprocal rank fusion."""
import json
import re
import uuid
from pathlib import Path


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u4e00-\u9fff]", text.lower())
    return [piece for word in words for piece in
            ([word] + word.split("-") if "-" in word else [word])]


def rrf(rankings: list[list[dict]], k: int = 60, top_k: int = 20) -> list[dict]:
    if k < 0 or top_k < 1:
        raise ValueError("Invalid RRF configuration")
    merged: dict[str, dict] = {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, 1):
            cid = item["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            record = merged.setdefault(cid, {**item, "fusion_score": 0.0})
            record.update({key: val for key, val in item.items()
                           if key.endswith("_score") and key != "fusion_score"})
            record["fusion_score"] += 1 / (k + rank)
    return sorted(merged.values(), key=lambda x: (-x["fusion_score"], x["chunk_id"]))[:top_k]


class Retriever:
    def __init__(self, config: dict):
        from qdrant_client import QdrantClient
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        self.config = config
        root = Path(config["index_dir"])
        if not (root / "chunks.json").exists():
            raise FileNotFoundError("Index missing; run python -m scripts.build_index")
        stored = json.loads((root / "metadata.json").read_text())
        if stored["embedding_model"] != config["embedding_model"]:
            raise ValueError("Embedding model changed; rebuild index")
        self.chunks = json.loads((root / "chunks.json").read_text(encoding="utf-8"))
        if not self.chunks:
            raise ValueError("Empty index")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.encoder = SentenceTransformer(config["embedding_model"], trust_remote_code=False)
        self.client = QdrantClient(path=str(root / "qdrant"))

    def search(self, query: str, mode: str = "hybrid") -> list[dict]:
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError("Unknown retrieval mode")
        dense, sparse = [], []
        if mode != "bm25":
            vec = self.encoder.encode([query], normalize_embeddings=True)[0].tolist()
            hits = self.client.query_points(collection_name="knowledge", query=vec,
                limit=self.config["dense_top_k"], with_payload=True).points
            dense = [{**h.payload, "dense_score": h.score} for h in hits]
        if mode != "dense":
            scores = self.bm25.get_scores(tokenize(query))
            sparse = [{**self.chunks[i], "sparse_score": float(scores[i])}
                      for i in sorted(range(len(scores)), key=lambda i: -scores[i])
                      [:self.config["sparse_top_k"]]]
        if mode == "dense":
            return dense
        if mode == "bm25":
            return sparse
        return rrf([dense, sparse], self.config["rrf_k"], self.config["fusion_top_k"])

    def close(self) -> None:
        self.client.close()


def build_index(chunks: list[dict], config: dict) -> None:
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer
    if not chunks:
        raise ValueError("No chunks to index")
    root = Path(config["index_dir"])
    if root.exists():
        raise FileExistsError("Use a new index_dir for rebuilding; existing indexes are never overwritten")
    encoder = SentenceTransformer(config["embedding_model"], trust_remote_code=False)
    vectors = encoder.encode([c["text"] for c in chunks], normalize_embeddings=True,
                             batch_size=config["embedding_batch_size"])
    root.mkdir(parents=True)
    client = QdrantClient(path=str(root / "qdrant"))
    try:
        client.create_collection("knowledge", vectors_config=models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.COSINE))
        for start in range(0, len(chunks), 64):
            client.upsert("knowledge", points=[models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                vector=v.tolist(), payload=c)
                for c, v in zip(chunks[start:start+64], vectors[start:start+64])])
        (root / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        (root / "metadata.json").write_text(json.dumps({"embedding_model": config["embedding_model"]}))
        # BM25 is reconstructed from the persisted corpus; no unsafe pickle.
    finally:
        client.close()
