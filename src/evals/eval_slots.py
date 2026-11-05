"""Slot extraction metrics."""

from typing import Any


def slot_f1(reference: dict[str, Any], prediction: dict[str, Any]) -> float:
    gold = {(key, str(value).lower()) for key, value in reference.items()}
    pred = {(key, str(value).lower()) for key, value in prediction.items()}
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    tp = len(gold & pred)
    precision = tp / len(pred)
    recall = tp / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
