"""Action-sequence metrics."""


def action_exact_match(reference: list[str], prediction: list[str]) -> float:
    return float(reference == prediction)


def action_step_f1(reference: list[str], prediction: list[str]) -> float:
    gold = {(index, action) for index, action in enumerate(reference)}
    pred = {(index, action) for index, action in enumerate(prediction)}
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    tp = len(gold & pred)
    return 2 * tp / (len(gold) + len(pred))
