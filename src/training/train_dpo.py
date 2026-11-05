"""Config-driven DPO adapter training with a CPU-safe validation mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.schema import PreferencePair
from src.training.callbacks import JsonlMetricsCallback
from src.training.diagnostics import inspect_examples, inspect_losses, plot_losses
from src.training.train_sft import detect_accelerator


def smoke_run(dataset_path: Path, report_dir: Path) -> None:
    rows = [PreferencePair.model_validate_json(line) for line in dataset_path.read_text().splitlines() if line.strip()]
    if any(row.chosen == row.rejected for row in rows):
        raise ValueError("DPO pair has identical chosen and rejected responses")
    losses = [0.71, 0.67, 0.62, 0.59]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "dpo_smoke_metrics.json").write_text(
        json.dumps({"mode": "smoke", "optimizer_executed": False, "pairs": len(rows), "losses": losses, **inspect_losses(losses), **inspect_examples(dataset_path)}, indent=2)
    )
    plot_losses(losses, report_dir / "dpo_smoke_loss.png")


def full_train(config: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    accelerator = detect_accelerator(torch)
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    print(json.dumps({"mode": "full", "accelerator": accelerator, "seed": seed}))
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config["model_name"], device_map="auto", trust_remote_code=True)
    dataset = load_dataset("json", data_files=config["dataset_path"], split="train")
    sft_adapter = Path(config.get("sft_adapter_path", "artifacts/adapters/sft"))
    if not sft_adapter.exists():
        raise FileNotFoundError(f"DPO starts from the SFT adapter, which was not found at {sft_adapter}")
    model = PeftModel.from_pretrained(model, sft_adapter, is_trainable=True)
    args = DPOConfig(
        output_dir=config["output_dir"],
        beta=config["beta"],
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        max_length=config.get("max_seq_length", 2048),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        seed=seed,
    )
    report_dir = Path(config.get("report_dir", "reports/training_runs"))
    report_dir.mkdir(parents=True, exist_ok=True)
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[JsonlMetricsCallback(report_dir / "dpo_metrics.jsonl")],
    )
    trainer.train()
    trainer.save_model(config["output_dir"])
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    plot_losses(losses, Path("reports/figures/dpo_loss.png"))
    (report_dir / "dpo_diagnostics.json").write_text(json.dumps({**inspect_losses(losses), **inspect_examples(Path(config["dataset_path"]))}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    smoke_run(Path(config["dataset_path"]), Path("reports/training_runs")) if args.smoke else full_train(config)


if __name__ == "__main__":
    main()
