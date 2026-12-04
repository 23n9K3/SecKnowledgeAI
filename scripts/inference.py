"""Four comparable inference modes; no fake fallback answers."""
import argparse
import json
from pathlib import Path

from src.model import generate, load_model
from src.rag import answer


class Runner:
    def __init__(self, config: dict, mode: str, adapter: str):
        if mode not in {"base", "rag", "qlora", "rag_qlora"}:
            raise ValueError("Unknown inference mode")
        self.config, self.mode = config, mode
        if "rag" in mode and not (Path(config["index_dir"]) / "chunks.json").is_file():
            raise FileNotFoundError("Knowledge index missing; run scripts.build_index first")
        self.model, self.tokenizer = load_model(config["model_name"],
            adapter if "qlora" in mode else None, config["load_in_4bit"], config["device_map"])
        self.retriever = self.reranker = None
        if "rag" in mode:
            from src.retriever import Retriever
            from src.reranker import Reranker
            self.retriever, self.reranker = Retriever(config), Reranker(config)

    def run(self, query: str) -> dict:
        def completion(messages: list[dict]) -> str:
            return generate(self.model, self.tokenizer, messages,
                            self.config["max_new_tokens"], self.config["temperature"])
        if self.retriever:
            return answer(query, self.retriever, self.reranker, completion, self.tokenizer, self.config)
        return {"answer": completion([{"role": "system", "content":
            "You are a cybersecurity knowledge assistant. Answer in the user's language. "
            "State when you do not know."}, {"role": "user", "content": query}]),
            "citations": [], "retrieved_ids": [], "structured_output_valid": None}

    def close(self) -> None:
        if self.retriever:
            self.retriever.close()
        del self.model
        import torch
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "rag", "qlora", "rag_qlora"], default="base")
    parser.add_argument("--query", required=True)
    parser.add_argument("--adapter", default="outputs/qlora/final")
    parser.add_argument("--config", default="configs/rag.yaml")
    args = parser.parse_args()
    import yaml
    runner = Runner(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.mode, args.adapter)
    try:
        print(json.dumps(runner.run(args.query), ensure_ascii=False, indent=2))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
