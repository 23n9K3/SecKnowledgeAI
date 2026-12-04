"""Real PEFT QLoRA training via TRL, using pretokenized assistant labels."""
import importlib.metadata
import json
import platform
import time
from pathlib import Path

from src.dataset import AssistantCollator, encode_assistant_only, read_jsonl, validate_sample
from src.model import require_gpu


def train(config: dict, train_path: str, validation_path: str, resume: str | None = None) -> None:
    torch = require_gpu()
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer
    options = dict(config["training"])
    max_length = options.pop("max_seq_length")
    set_seed(options["seed"])
    train_rows, validation_rows = read_jsonl(train_path), read_jsonl(validation_path)
    if not train_rows or not validation_rows:
        raise ValueError("Training and validation data must both be nonempty")
    for row in train_rows + validation_rows:
        validate_sample(row)
        if row.get("review_status") == "pending":
            raise ValueError("Teacher candidates must be reviewed before training")
    if {r["source_doc_id"] for r in train_rows} & {r["source_doc_id"] for r in validation_rows}:
        raise ValueError("Train/validation source document leakage")
    name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=config["model"]["trust_remote_code"])
    tokenizer.pad_token = tokenizer.eos_token
    q = config["quantization"]
    if q["compute_dtype"] != "bfloat16":
        raise ValueError("Only bfloat16 compute is supported by this recipe")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=q["quant_type"],
        bnb_4bit_use_double_quant=q["double_quant"], bnb_4bit_compute_dtype=torch.bfloat16) if q["load_in_4bit"] else None
    model = AutoModelForCausalLM.from_pretrained(name,
        trust_remote_code=config["model"]["trust_remote_code"], dtype=torch.bfloat16,
        quantization_config=quant, device_map={"": torch.cuda.current_device()})
    targets = config["lora"]["target_modules"]
    available = {n.split(".")[-1] for n, _ in model.named_modules()}
    if set(targets) - available:
        raise ValueError(f"Missing LoRA modules: {set(targets) - available}")
    model.config.use_cache = False
    if quant:
        model = prepare_model_for_kbit_training(model,
            use_gradient_checkpointing=options["gradient_checkpointing"])
    lora = config["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"], target_modules=targets, task_type="CAUSAL_LM"))
    if options["gradient_checkpointing"]:
        model.enable_input_require_grads()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    prepared = [Dataset.from_list([encode_assistant_only(r["messages"], tokenizer, max_length)
                                  for r in rows]) for rows in (train_rows, validation_rows)]
    args = SFTConfig(**options, max_length=max_length, bf16=True, fp16=False,
        eval_strategy="epoch", save_strategy="epoch", logging_steps=1, report_to="none",
        packing=False, dataset_kwargs={"skip_prepare_dataset": True},
        gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = SFTTrainer(model=model, args=args, processing_class=tokenizer,
        train_dataset=prepared[0], eval_dataset=prepared[1],
        data_collator=AssistantCollator(tokenizer.pad_token_id))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume)
    validation = trainer.evaluate()
    final = Path(options["output_dir"]) / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    trainer.state.save_to_json(str(final.parent / "trainer_state.json"))
    metrics = {"training": result.metrics, "validation": validation,
        "seconds": time.perf_counter() - start, "total_parameters": total,
        "trainable_parameters": trainable, "trainable_ratio": trainable / total,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(), "config": config,
        "versions": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "peft", "trl", "bitsandbytes")}}
    (final.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
