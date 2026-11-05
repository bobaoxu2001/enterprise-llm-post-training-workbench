"""Dataset and training-run diagnostics with actionable flags."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


def inspect_examples(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    lengths = [len(row.get("prompt", "")) + len(row.get("response", row.get("chosen", ""))) for row in rows]
    fingerprints = [hashlib.sha256((row.get("prompt", "") + row.get("response", row.get("chosen", ""))).encode()).hexdigest() for row in rows]
    intents: Counter[str] = Counter()
    corrupted: list[int] = []
    for index, row in enumerate(rows):
        try:
            target = json.loads(row.get("response", row.get("chosen", "{}")))
            intents[str(target.get("intent", "<missing>"))] += 1
        except json.JSONDecodeError:
            corrupted.append(index)
    threshold = mean(lengths) + 2 * pstdev(lengths) if len(lengths) > 1 else (lengths[0] if lengths else 0)
    return {
        "examples": len(rows),
        "duplicate_examples": len(fingerprints) - len(set(fingerprints)),
        "corrupted_json_indices": corrupted,
        "very_long_example_indices": [i for i, value in enumerate(lengths) if value > threshold],
        "intent_distribution": dict(intents.most_common()),
        "majority_class_share": round(max(intents.values(), default=0) / max(sum(intents.values()), 1), 3),
    }


def inspect_losses(losses: list[float]) -> dict[str, Any]:
    if not losses:
        return {"loss_points": 0, "suspicious_spikes": [], "overfitting_warning": False}
    deltas = [losses[i] - losses[i - 1] for i in range(1, len(losses))]
    scale = pstdev(deltas) if len(deltas) > 1 else 0
    spikes = [i + 1 for i, delta in enumerate(deltas) if scale and delta > 2 * scale]
    tail = losses[max(0, len(losses) * 3 // 4) :]
    return {"loss_points": len(losses), "suspicious_spikes": spikes, "overfitting_warning": len(tail) > 2 and tail[-1] > min(tail) * 1.1}


def find_regressions(eval_results: dict[str, Any], tuned_variant: str = "sft") -> list[dict[str, str]]:
    """Find cases baseline got right but a tuned adapter got wrong."""
    by_key = {(row["id"], row["variant"]): row for row in eval_results.get("traces", [])}
    regressions: list[dict[str, str]] = []
    ids = {row["id"] for row in eval_results.get("traces", [])}
    for example_id in sorted(ids):
        baseline = by_key.get((example_id, "baseline"))
        tuned = by_key.get((example_id, tuned_variant))
        if not baseline or not tuned or not baseline.get("prediction") or not tuned.get("prediction"):
            continue
        gold_intent = baseline["gold"]["intent"]
        if baseline["prediction"]["intent"] == gold_intent and tuned["prediction"]["intent"] != gold_intent:
            regressions.append(
                {
                    "id": example_id,
                    "baseline_intent": baseline["prediction"]["intent"],
                    "tuned_intent": tuned["prediction"]["intent"],
                    "gold_intent": gold_intent,
                }
            )
    return regressions


def plot_losses(losses: list[float], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7, 4))
        plt.plot(range(1, len(losses) + 1), losses, marker="o", color="#5b5bd6")
        plt.xlabel("Logging step")
        plt.ylabel("Training loss")
        plt.title("Adapter training diagnostics")
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(output, dpi=160)
        plt.close()
    except ImportError:
        output.with_suffix(".txt").write_text("matplotlib is required to render loss curves\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/training_runs/dataset_diagnostics.json"))
    parser.add_argument("--eval-results", type=Path)
    parser.add_argument("--tuned-variant", default="sft")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = inspect_examples(args.dataset)
    if args.eval_results and args.eval_results.exists():
        report["regressions_against_baseline"] = find_regressions(json.loads(args.eval_results.read_text()), args.tuned_variant)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
