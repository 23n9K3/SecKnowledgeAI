"""CPU-only tests. Fake tokenizers exercise algorithms without model downloads."""
import importlib
import json
from pathlib import Path

import pytest

from src.dataset import deduplicate, encode_assistant_only, read_jsonl, split_groups, validate_sample
from src.ingest import chunk_text, parse_document
from src.metrics import citation_validity, exact_match, mrr_at_k, ndcg_at_k, recall_at_k, token_f1
from src.rag import validate_answer
from src.retriever import rrf, tokenize


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, ids, **kwargs):
        return "".join(ids)

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>" + m["content"] + "<end>" for m in messages)
        return list(text + ("<assistant>" if add_generation_prompt else ""))


def test_chunk_overlap_and_stable_id():
    meta = {"doc_id": "rfc", "page_number": 1}
    chunks = chunk_text("abcdefghij", CharacterTokenizer(), meta, 5, 2)
    assert [c["text"] for c in chunks] == ["abcde", "defgh", "ghij"]
    assert chunks == chunk_text("abcdefghij", CharacterTokenizer(), meta, 5, 2)
    assert len({c["chunk_id"] for c in chunks}) == 3


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("x", CharacterTokenizer(), {}, 5, 5)


def test_txt_page_numbers(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("page one\fpage two", encoding="utf-8")
    assert parse_document(path) == [(1, "page one"), (2, "page two")]


def test_rrf_formula_and_duplicates():
    a, b = {"chunk_id": "a"}, {"chunk_id": "b"}
    ranked = rrf([[a, b], [b]], k=60)
    assert ranked[0]["chunk_id"] == "b"
    assert ranked[0]["fusion_score"] == pytest.approx(1/62 + 1/61)
    assert rrf([[a, a]])[0]["fusion_score"] == pytest.approx(1/61)


def test_security_tokenization():
    result = tokenize("ML-KEM-768 AES-GCM RFC 8446")
    assert {"ml-kem-768", "768", "aes-gcm", "rfc", "8446"} <= set(result)


def test_dataset_examples_and_independent_evaluation():
    training = read_jsonl("data/sample_sft.jsonl")
    for row in training:
        validate_sample(row)
    evaluation = read_jsonl("data/sample_eval.jsonl")
    assert 10 <= len(training) <= 20
    assert not ({r["source_doc_id"] for r in training} & {r["source_doc_id"] for r in evaluation})


def test_dataset_bad_role():
    sample = read_jsonl("data/sample_sft.jsonl")[0]
    sample["messages"][1]["role"] = "assistant"
    with pytest.raises(ValueError):
        validate_sample(sample)


def test_group_split_and_deduplication():
    rows = read_jsonl("data/sample_sft.jsonl")
    assert len(deduplicate(rows + rows)) == len(rows)
    train, val = split_groups(rows, excluded_docs={"fips203"})
    assert not {r["source_doc_id"] for r in train} & {r["source_doc_id"] for r in val}
    assert all(r["source_doc_id"] != "fips203" for r in train + val)


def test_assistant_only_mask():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                {"role": "assistant", "content": "ANSWER"}]
    encoded = encode_assistant_only(messages, CharacterTokenizer(), 200)
    assert "".join(v for v in encoded["labels"] if v != -100) == "ANSWER<end>"
    assert encoded["labels"][:10] == [-100] * 10
    with pytest.raises(ValueError):
        encode_assistant_only(messages, CharacterTokenizer(), 5)


def test_multiturn_only_final_completion():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "OLD"}, {"role": "user", "content": "FOLLOWUP"},
                {"role": "assistant", "content": "NEW"}]
    result = encode_assistant_only(messages, CharacterTokenizer(), 300)
    assert "".join(v for v in result["labels"] if v != -100) == "NEW<end>"


def test_template_mismatch_fails_closed():
    class BadTokenizer(CharacterTokenizer):
        def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
            return list("mismatch") if add_generation_prompt else list("other")
    with pytest.raises(ValueError, match="prefix mismatch"):
        encode_assistant_only([{"role": "user", "content": "Q"},
                               {"role": "assistant", "content": "A"}], BadTokenizer(), 100)


def test_recall_multiple_relevant():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert recall_at_k(["a"], set(), 1) == 0


def test_mrr_first_hit_and_miss():
    assert mrr_at_k(["x", "a"], {"a"}, 10) == 0.5
    assert mrr_at_k(["x", "a"], {"a"}, 1) == 0


def test_ndcg_and_lexical_metrics():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == 1
    assert ndcg_at_k(["a", "a"], {"a", "b"}, 10) < 1
    assert exact_match("TLS 1.3!", "tls 1.3") == 1
    assert token_f1("TLS TLS", "TLS") == pytest.approx(2/3)


def test_citation_whitelist_metadata():
    evidence = [{"chunk_id": "a", "title": "RFC", "page_number": 3,
                 "source_url": "https://www.rfc-editor.org/"}]
    result = validate_answer(json.dumps({"answer": "fact", "citation_ids": ["a"], "refused": False}), evidence)
    assert result["citations"] == evidence
    with pytest.raises(ValueError):
        validate_answer('{"answer":"fake","citation_ids":["invented"],"refused":false}', evidence)
    assert citation_validity([], {"a"}) is None


def test_imports_do_not_load_models():
    for module in ("src.trainer", "src.model", "scripts.inference", "scripts.evaluate"):
        importlib.import_module(module)


def test_all_cli_help_without_gpu():
    import subprocess
    import sys
    for path in Path("scripts").glob("*.py"):
        if path.stem == "__init__":
            continue
        result = subprocess.run([sys.executable, "-m", f"scripts.{path.stem}", "--help"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
