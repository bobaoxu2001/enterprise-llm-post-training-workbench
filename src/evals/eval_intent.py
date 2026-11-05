"""Intent classification metrics."""


def intent_accuracy(references: list[str], predictions: list[str]) -> float:
    if len(references) != len(predictions):
        raise ValueError("reference and prediction lengths differ")
    return sum(a == b for a, b in zip(references, predictions, strict=True)) / len(references) if references else 0.0
