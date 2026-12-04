"""Train a real QLoRA adapter; requires CUDA GPU and downloaded datasets."""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora.yaml")
    parser.add_argument("--train", default="data/generated/train.jsonl")
    parser.add_argument("--validation", default="data/generated/validation.jsonl")
    parser.add_argument("--resume", help="Checkpoint directory")
    args = parser.parse_args()
    import yaml
    from src.trainer import train
    train(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.train, args.validation, args.resume)


if __name__ == "__main__":
    main()
