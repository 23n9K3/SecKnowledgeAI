"""BGE cross-encoder ranking; retains raw logits."""
class Reranker:
    def __init__(self, config: dict):
        from sentence_transformers import CrossEncoder
        self.config = config
        self.model = CrossEncoder(config["reranker_model"], trust_remote_code=False)

    def rank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []
        import torch
        scores = self.model.predict([[query, c["text"]] for c in candidates],
            batch_size=self.config["rerank_batch_size"], activation_fn=torch.nn.Identity())
        ranked = [{**c, "rerank_score": float(s)} for c, s in zip(candidates, scores)]
        return sorted(ranked, key=lambda c: -c["rerank_score"])[:self.config["rerank_top_k"]]
