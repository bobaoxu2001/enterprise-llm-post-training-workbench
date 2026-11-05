"""Run the same cases through model variants and produce comparable metrics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import yaml

from src.data.schema import SFTExample, StructuredResponse
from src.evals.eval_actions import action_exact_match, action_step_f1
from src.evals.eval_intent import intent_accuracy
from src.evals.eval_policy_compliance import hallucination_heuristic, policy_violation
from src.evals.eval_slots import slot_f1
from src.inference.generate import generate_prediction


def split_prompt(prompt: str) -> tuple[str, str]:
    before, conversation = prompt.split("Conversation:\n", 1)
    policy = before.split("Policy context:", 1)[-1].strip().splitlines()[0]
    return conversation, policy


def evaluate_variant(examples: list[SFTExample], variant: str) -> tuple[dict[str, float], list[dict[str, Any]]]:
    golds = [StructuredResponse.model_validate_json(row.response) for row in examples]
    predictions = []
    traces: list[dict[str, Any]] = []
    valid_json = 0
    slot_cases: list[tuple[StructuredResponse, Any]] = []
    started = perf_counter()
    for row, gold in zip(examples, golds, strict=True):
        try:
            conversation, policy = split_prompt(row.prompt)
            prediction = generate_prediction(conversation, policy, variant)
            valid_json += 1
            traces.append({"id": row.id, "variant": variant, "gold": gold.model_dump(), "prediction": prediction.model_dump(), "error": None})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            prediction = None
            traces.append({"id": row.id, "variant": variant, "gold": gold.model_dump(), "prediction": None, "error": str(exc)})
        predictions.append(prediction)
        if gold.slots:
            slot_cases.append((gold, prediction))
    elapsed = perf_counter() - started
    predicted_intents = [x.intent if x else "<invalid_json>" for x in predictions]
    count = max(len(examples), 1)
    metrics = {
        "intent_accuracy": intent_accuracy([x.intent for x in golds], predicted_intents),
        "slot_f1": (sum(slot_f1(g.slots, p.slots) if p else 0 for g, p in slot_cases) / len(slot_cases) if slot_cases else 0.0),
        "slot_reference_coverage": len(slot_cases) / count,
        "action_exact_match": sum(action_exact_match(g.recommended_actions, p.recommended_actions) if p else 0 for g, p in zip(golds, predictions, strict=True)) / count,
        "action_step_f1": sum(action_step_f1(g.recommended_actions, p.recommended_actions) if p else 0 for g, p in zip(golds, predictions, strict=True)) / count,
        "json_validity_rate": valid_json / count,
        "policy_violation_rate": sum(policy_violation(p.model_dump()) if p else 1 for p in predictions) / count,
        "hallucination_rate": sum(hallucination_heuristic(g.slots, p.slots) if p else 1 for g, p in zip(golds, predictions, strict=True)) / count,
        "latency_ms": mean(p.latency_ms for p in predictions if p) if valid_json else 0.0,
        "tokens_per_second": sum(len(json.dumps(p.model_dump()).split()) for p in predictions if p) / max(elapsed, 1e-9),
    }
    return metrics, traces


def evaluate_gates(metrics: dict[str, float], gates: dict[str, float]) -> dict[str, Any]:
    maximum_metrics = {"policy_violation_rate", "hallucination_rate", "latency_ms"}
    checks = {name: (metrics.get(name, float("inf")) <= threshold if name in maximum_metrics else metrics.get(name, float("-inf")) >= threshold) for name, threshold in gates.items()}
    return {"passed": all(checks.values()), "checks": checks}


def run(dataset: Path, output: Path, variants: list[str], gates: dict[str, float] | None = None) -> dict[str, Any]:
    examples = [SFTExample.model_validate_json(line) for line in dataset.read_text().splitlines() if line.strip()]
    limit = int(os.getenv("EVAL_MAX_EXAMPLES", "50"))
    examples = examples[:limit]
    results: dict[str, Any] = {"provenance": "mock backend" if os.getenv("INFERENCE_BACKEND", "mock") == "mock" else "model generation", "example_count": len(examples), "models": {}, "traces": []}
    for variant in variants:
        metrics, traces = evaluate_variant(examples, variant)
        results["models"][variant] = metrics
        if gates:
            results.setdefault("deployment_gates", {})[variant] = evaluate_gates(metrics, gates)
        results["traces"].extend(traces)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/eval_results.json"))
    parser.add_argument("--variants", nargs="+", default=["baseline", "sft", "dpo"])
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
    print(json.dumps(run(args.dataset, args.output, args.variants, config.get("required_gates")), indent=2))


if __name__ == "__main__":
    main()
