"""Lazy real GPU loading; shared non-thinking chat template."""
from pathlib import Path
from typing import Any


def require_gpu() -> Any:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA GPU required; CPU source tests never load models")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires a BF16-capable GPU")
    return torch


def load_model(name: str, adapter: str | None = None, load_in_4bit: bool = True,
               device_map: str = "auto") -> tuple[Any, Any]:
    if adapter and not (Path(adapter) / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter config missing: {adapter}")
    torch = require_gpu()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=False,
        dtype=torch.bfloat16, quantization_config=quant, device_map=device_map)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tokenizer


def generate(model: Any, tokenizer: Any, messages: list[dict], max_new_tokens: int = 512,
             temperature: float = 0.0) -> str:
    import torch
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
    if inputs["input_ids"].shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt exceeds model context window")
    kwargs = {"temperature": temperature, "top_p": 0.9} if temperature > 0 else {}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0, pad_token_id=tokenizer.eos_token_id, **kwargs)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
