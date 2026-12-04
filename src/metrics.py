"""Deterministic retrieval and lexical metrics; not factuality judgments."""
import math
import re
from collections import Counter


def recall_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    return len(set(predicted[:k]) & relevant) / len(relevant) if relevant else 0.0


def mrr_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    return next((1 / i for i, cid in enumerate(predicted[:k], 1) if cid in relevant), 0.0)


def ndcg_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    seen = set()
    dcg = 0.0
    for i, cid in enumerate(predicted[:k], 1):
        if cid in relevant and cid not in seen:
            dcg += 1 / math.log2(i + 1)
        seen.add(cid)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.casefold())


def exact_match(answer: str, reference: str) -> float:
    return float(tokens(answer) == tokens(reference))


def token_f1(answer: str, reference: str) -> float:
    a, b = Counter(tokens(answer)), Counter(tokens(reference))
    common = sum((a & b).values())
    if not a or not b:
        return float(a == b)
    return 2 * common / (sum(a.values()) + sum(b.values()))


def citation_validity(ids: list[str], allowed: set[str]) -> float | None:
    return sum(cid in allowed for cid in ids) / len(ids) if ids else None
