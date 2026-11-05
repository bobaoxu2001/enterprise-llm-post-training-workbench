"""Render a reviewer-friendly Markdown evaluation report from raw results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(results: dict) -> str:
    columns = ["intent_accuracy", "slot_f1", "action_exact_match", "action_step_f1", "json_validity_rate", "policy_violation_rate", "hallucination_rate", "latency_ms"]
    lines = [
        "# Evaluation report",
        "",
        f"> Evidence status: **{results['provenance']}**, {results['example_count']} ABCD-derived examples. Mock results validate the harness; they are not fine-tuning claims.",
        "",
        "## Metric comparison",
        "",
        "| Model | Intent acc. | Slot F1 | Action EM | Action F1 | JSON valid | Policy violation | Hallucination | Latency ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in results["models"].items():
        values = [metrics[key] for key in columns]
        lines.append(f"| {name} | " + " | ".join(f"{value:.3f}" for value in values) + " |")
    slot_coverage = next(iter(results["models"].values())).get("slot_reference_coverage", 0.0) if results["models"] else 0.0
    lines += [
        "",
        (
            f"Slot-reference coverage is **{slot_coverage:.1%}**. Slot F1 is reported as 0 when no example at the "
            "leakage-safe cut contains a grounded slot; it must not be read as a model failure or success."
        ),
    ]
    traces = results.get("traces", [])
    wins = [x for x in traces if x["prediction"] and x["prediction"]["intent"] == x["gold"]["intent"]][:2]
    failures = [x for x in traces if not x["prediction"] or x["prediction"]["intent"] != x["gold"]["intent"]][:2]
    lines += ["", "## Example wins", ""]
    lines += [f"- `{x['id']}`: recovered intent `{x['gold']['intent']}` with strict JSON output." for x in wins] or ["- No wins in this smoke sample."]
    lines += ["", "## Example failures", ""]
    lines += [f"- `{x['id']}`: expected `{x['gold']['intent']}`, predicted `{x['prediction']['intent'] if x['prediction'] else 'invalid JSON'}`." for x in failures] or [
        "- No failures in this smoke sample."
    ]
    gates = results.get("deployment_gates", {})
    lines += ["", "## Deployment gate", ""]
    if gates:
        lines += [f"- **{name}**: {'PASS' if gate['passed'] else 'FAIL'} (all configured checks)" for name, gate in gates.items()]
    else:
        lines += ["- No deployment thresholds were configured for this run."]
    lines += [
        "",
        "## Error taxonomy",
        "",
        "- Intent boundary errors: similar support flows collapse into broad keyword rules.",
        "- Slot omissions: the smoke backend extracts order IDs only.",
        "- Workflow ordering errors: actions require policy-specific validation beyond lexical matching.",
        "",
        "## Recommended next experiments",
        "",
        "1. Run baseline Qwen3 generation and freeze this eval set before tuning.",
        "2. Train SFT with three seeds; compare bootstrap confidence intervals, not a single score.",
        "3. Add human-reviewed preference pairs focused on policy boundaries before DPO.",
        "4. Gate deployment on JSON validity, policy violations, and slice-level regressions.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("reports/eval_results.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/eval_report.md"))
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text())))


if __name__ == "__main__":
    main()
