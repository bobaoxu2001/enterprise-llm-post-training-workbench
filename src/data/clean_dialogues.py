"""Normalize ABCD records and emit a machine-readable data-quality audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.data.schema import CleanDialogue, Turn

SENSITIVE_KEYS = {"customer_name", "email", "phone", "street_address", "full_address", "username"}


def _safe_slots(scenario: dict[str, Any]) -> dict[str, Any]:
    slots: dict[str, Any] = {}
    for group in ("personal", "order", "product"):
        for key, value in scenario.get(group, {}).items():
            if key not in SENSITIVE_KEYS and key not in {"image_url", "products"}:
                slots[key] = value
    return slots


def _sensitive_values(scenario: dict[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for group in ("personal", "order", "product"):
        for key, value in scenario.get(group, {}).items():
            if key in SENSITIVE_KEYS and isinstance(value, (str, int, float)) and str(value):
                values[str(value).lower()] = f"<{key}>"
    return values


def _redact(value: Any, replacements: dict[str, str]) -> str:
    text = str(value)
    for sensitive, placeholder in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        text = text.replace(sensitive, placeholder).replace(sensitive.title(), placeholder)
        text = text.replace(sensitive.upper(), placeholder)
    return text


def normalize_record(record: dict[str, Any]) -> CleanDialogue:
    scenario = record.get("scenario") or {}
    intent = str(scenario.get("subflow") or scenario.get("flow") or "unknown")
    flow = str(scenario.get("flow") or intent)
    replacements = _sensitive_values(scenario)
    turns: list[Turn] = []
    delexed = record.get("delexed")
    if isinstance(delexed, list) and delexed:
        for raw_turn in delexed:
            targets = raw_turn.get("targets") or []
            action = targets[2] if len(targets) > 2 else None
            args = targets[3] if len(targets) > 3 and isinstance(targets[3], list) else []
            turns.append(
                Turn(
                    speaker=raw_turn["speaker"],
                    text=_redact(raw_turn["text"], replacements),
                    intent=targets[0] if targets else intent,
                    action=action,
                    action_args=[_redact(x, replacements) for x in args],
                )
            )
    else:
        for speaker, text in record.get("original", []):
            turns.append(Turn(speaker=speaker, text=_redact(text, replacements), intent=intent))
    policy = f"Follow the approved {flow}/{intent} support workflow. Ask for required information before taking actions; never invent customer details."
    return CleanDialogue(
        dialogue_id=str(record["convo_id"]),
        intent=intent,
        flow=flow,
        policy_context=policy,
        slots=_safe_slots(scenario),
        turns=turns,
        source_split=str(record.get("source_split", "sample")),
    )


def clean_records(records: Iterable[dict[str, Any]]) -> tuple[list[CleanDialogue], dict[str, Any]]:
    cleaned: list[CleanDialogue] = []
    malformed: list[dict[str, str]] = []
    seen: set[str] = set()
    duplicates = 0
    for index, record in enumerate(records):
        try:
            dialogue = normalize_record(record)
            fingerprint = hashlib.sha256("\n".join(f"{t.speaker}:{t.text}" for t in dialogue.turns).encode()).hexdigest()
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            cleaned.append(dialogue)
        except Exception as exc:  # audit malformed upstream rows without halting the batch
            malformed.append({"index": str(index), "error": str(exc)})
    lengths = [len(row.turns) for row in cleaned]
    intents = Counter(row.intent for row in cleaned)
    sequences = Counter(" > ".join(t.action for t in row.turns if t.action) or "<none>" for row in cleaned)
    report = {
        "input_records": len(cleaned) + len(malformed) + duplicates,
        "valid_records": len(cleaned),
        "malformed_count": len(malformed),
        "malformed_examples": malformed[:20],
        "duplicate_conversations": duplicates,
        "missing_fields": {"intent": sum(not x.intent for x in cleaned), "turns": sum(not x.turns for x in cleaned)},
        "dialogue_length": {"min": min(lengths, default=0), "median": median(lengths) if lengths else 0, "mean": round(mean(lengths), 2) if lengths else 0, "max": max(lengths, default=0)},
        "intent_distribution": dict(intents.most_common()),
        "action_sequence_distribution": dict(sequences.most_common(25)),
    }
    return cleaned, report


def load_records(input_path: Path) -> list[dict[str, Any]]:
    """Load either the sample list or ABCD's train/dev/test mapping."""
    payload = json.loads(input_path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        rows: list[dict[str, Any]] = []
        for split in ("train", "dev", "test"):
            for row in payload.get(split, []):
                rows.append({**row, "source_split": split})
        return rows
    raise ValueError("ABCD input must be a list or a train/dev/test mapping")


def run(input_path: Path, output_path: Path, report_path: Path) -> dict[str, Any]:
    records = load_records(input_path)
    cleaned, report = clean_records(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(row.model_dump_json() + "\n" for row in cleaned))
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/abcd_sample.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/dialogues.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_quality_report.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.report), indent=2))


if __name__ == "__main__":
    main()
