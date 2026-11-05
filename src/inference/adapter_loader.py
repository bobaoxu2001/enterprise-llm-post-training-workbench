"""Lazy model and PEFT adapter loader so API imports remain CPU-safe."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_model(variant: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", trust_remote_code=True)
    if variant != "baseline":
        from peft import PeftModel

        adapter = Path(os.getenv(f"{variant.upper()}_ADAPTER_PATH", f"artifacts/adapters/{variant}"))
        if not adapter.exists():
            raise FileNotFoundError(f"{variant} adapter not found at {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer
