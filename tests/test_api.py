from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_and_predict(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    assert client.get("/health").status_code == 200
    response = client.post("/predict", json={"conversation": "Where is refund for order 1234567890?", "policy_context": "Verify first", "model_variant": "baseline"})
    assert response.status_code == 200
    assert response.json()["intent"] == "refund_status"
    assert response.json()["slots"]["order_id"] == "1234567890"


def test_evaluate_one(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    payload = {"conversation": "refund please", "policy_context": "", "model_variant": "baseline"}
    reference = {"intent": "refund_status", "slots": {}, "recommended_actions": ["pull-up-account", "validate-purchase"], "policy_rationale": "verify", "agent_response": "help"}
    response = client.post("/evaluate-one", json={"request": payload, "reference": reference})
    assert response.status_code == 200
    assert response.json()["intent_correct"] == 1.0


def test_feedback_is_persisted(monkeypatch, tmp_path) -> None:
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("FEEDBACK_PATH", str(path))
    response = client.post(
        "/feedback",
        json={"conversation": "refund please", "model_variant": "sft", "rating": 4},
    )
    assert response.status_code == 202
    assert path.read_text().count("\n") == 1
