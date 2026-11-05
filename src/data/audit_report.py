"""Render data-quality charts and a compact Markdown audit from the cleaner report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(report: dict, output: Path, figure: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.parent.mkdir(parents=True, exist_ok=True)
    intents = report.get("intent_distribution", {})
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.5))
        plt.bar(list(intents), list(intents.values()), color="#4F46E5")
        plt.title("ABCD intent distribution")
        plt.ylabel("Dialogues")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(figure, dpi=160)
        plt.close()
    except ImportError:
        figure.with_suffix(".txt").write_text("Install matplotlib to render this chart.\n")
    length = report.get("dialogue_length", {})
    output.write_text(
        "\n".join(
            [
                "# Data quality audit",
                "",
                "> Generated from the checked-in, deidentified ABCD sample. Run `make data-full` for the full corpus.",
                "",
                f"- Input records: {report.get('input_records', 0)}",
                f"- Valid records: {report.get('valid_records', 0)}",
                f"- Malformed records: {report.get('malformed_count', 0)}",
                f"- Duplicate conversations removed: {report.get('duplicate_conversations', 0)}",
                f"- Turn count (min / median / mean / max): {length.get('min', 0)} / {length.get('median', 0)} / {length.get('mean', 0)} / {length.get('max', 0)}",
                "",
                "The sample is a pipeline fixture, not a representative training slice. Full-corpus class balance and policy coverage must be re-audited before training.",
                "",
            ]
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("reports/data_quality_report.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/data_quality_report.md"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/intent_distribution.png"))
    args = parser.parse_args()
    render(json.loads(args.input.read_text()), args.output, args.figure)


if __name__ == "__main__":
    main()
