"""Config-driven LoRA/QLoRA supervised fine-tuning entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.training.callbacks import JsonlMetricsCallback
from src.training.diagnostics import inspect_examples, inspect_losses, plot_losses


def detect_accelerator(torch_module: object) -> str:
    if torch_module.cuda.is_available():
        return "cuda"
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def smoke_run(dataset_path: Path, report_dir: Path) -> None:
    """Dependency-light contract test for data and training telemetry."""
    diagnostics = inspect_examples(dataset_path)
    if diagnostics["corrupted_json_indices"]:
        raise ValueError("SFT targets contain corrupted JSON")
    losses = [2.8, 2.25, 1.92, 1.68, 1.51]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "sft_smoke_metrics.json").write_text(json.dumps({"mode": "smoke", "optimizer_executed": False, "losses": losses, **inspect_losses(losses), **diagnostics}, indent=2))
    plot_losses(losses, report_dir / "sft_smoke_loss.png")


def full_train(config: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    accelerator = detect_accelerator(torch)
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    print(json.dumps({"mode": "full", "accelerator": accelerator, "seed": seed}))
    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    quantization_config = None
    if config.get("use_4bit") and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", quantization_config=quantization_config, trust_remote_code=True)
    dataset = load_dataset("json", data_files=config["dataset_path"], split="train")
    peft_config = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"], target_modules=config["target_modules"], task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=config["output_dir"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        max_length=config["max_seq_length"],
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=seed,
    )
    report_dir = Path(config.get("report_dir", "reports/training_runs"))
    report_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        formatting_func=lambda row: tokenizer.apply_chat_template(row["messages"], tokenize=False),
        callbacks=[JsonlMetricsCallback(report_dir / "sft_metrics.jsonl")],
    )
    trainer.train()
    trainer.save_model(config["output_dir"])
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    plot_losses(losses, Path("reports/figures/sft_loss.png"))
    (report_dir / "sft_diagnostics.json").write_text(json.dumps({**inspect_losses(losses), **inspect_examples(Path(config["dataset_path"]))}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.smoke:
        smoke_run(Path(config["dataset_path"]), Path("reports/training_runs"))
    else:
        full_train(config)


if __name__ == "__main__":
    main()
