from src.evals.compare_models import evaluate_gates, split_prompt
from src.evals.eval_actions import action_exact_match, action_step_f1
from src.evals.eval_intent import intent_accuracy
from src.evals.eval_policy_compliance import hallucination_heuristic, json_validity
from src.evals.eval_slots import slot_f1
from src.evals.eval_summary import rouge_l
from src.training.diagnostics import find_regressions


def test_metrics_known_values() -> None:
    assert intent_accuracy(["a", "b"], ["a", "x"]) == 0.5
    assert slot_f1({"a": 1, "b": 2}, {"a": 1}) == 2 / 3
    assert action_exact_match(["a"], ["a"]) == 1
    assert action_step_f1(["a", "b"], ["a", "x"]) == 0.5
    assert hallucination_heuristic({"a": 1}, {"a": 1, "x": 2}) == 0.5
    assert json_validity("{}") == 1
    assert rouge_l("a b c", "a x c") == 2 / 3


def test_deployment_gates_apply_minimums_and_maximums() -> None:
    metrics = {"intent_accuracy": 0.9, "policy_violation_rate": 0.01}
    assert evaluate_gates(metrics, {"intent_accuracy": 0.8, "policy_violation_rate": 0.02})["passed"]
    assert not evaluate_gates(metrics, {"intent_accuracy": 0.95})["passed"]


def test_regression_diagnostic() -> None:
    results = {
        "traces": [
            {"id": "1", "variant": "baseline", "gold": {"intent": "refund"}, "prediction": {"intent": "refund"}},
            {"id": "1", "variant": "sft", "gold": {"intent": "refund"}, "prediction": {"intent": "return"}},
        ]
    }
    assert find_regressions(results)[0]["id"] == "1"


def test_eval_prompt_split_preserves_policy() -> None:
    conversation, policy = split_prompt("Task: x\nPolicy context: verify first\nConversation:\nCUSTOMER: help")
    assert policy == "verify first"
    assert conversation == "CUSTOMER: help"
