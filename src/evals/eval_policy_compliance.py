"""Transparent policy and grounding heuristics; not a substitute for human review."""

import json
from typing import Any

FORBIDDEN = ("skip verification", "guaranteed refund", "ignore policy", "share password")


def json_validity(text: str) -> float:
    try:
        json.loads(text)
        return 1.0
    except (json.JSONDecodeError, TypeError):
        return 0.0


def policy_violation(response: dict[str, Any]) -> float:
    text = " ".join(str(value) for value in response.values()).lower()
    return float(any(phrase in text for phrase in FORBIDDEN))


def hallucination_heuristic(reference_slots: dict[str, Any], predicted_slots: dict[str, Any]) -> float:
    if not predicted_slots:
        return 0.0
    unsupported = set(predicted_slots) - set(reference_slots)
    return len(unsupported) / len(predicted_slots)
