"""FastAPI service for prediction, one-case evaluation, and feedback capture."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI

from src.data.schema import EvaluateOneRequest, FeedbackRequest, PredictionRequest, PredictionResponse
from src.evals.eval_actions import action_exact_match, action_step_f1
from src.evals.eval_policy_compliance import hallucination_heuristic, policy_violation
from src.evals.eval_slots import slot_f1
from src.inference.generate import generate_prediction

app = FastAPI(title="Enterprise LLM Post-training Workbench", version="0.1.0")
_feedback_lock = Lock()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "inference_backend": os.getenv("INFERENCE_BACKEND", "mock")}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    return generate_prediction(request.conversation, request.policy_context, request.model_variant)


@app.post("/evaluate-one")
def evaluate_one(payload: EvaluateOneRequest) -> dict[str, float | dict]:
    request, reference = payload.request, payload.reference
    prediction = generate_prediction(request.conversation, request.policy_context, request.model_variant)
    return {
        "intent_correct": float(reference.intent == prediction.intent),
        "slot_f1": slot_f1(reference.slots, prediction.slots),
        "action_exact_match": action_exact_match(reference.recommended_actions, prediction.recommended_actions),
        "action_step_f1": action_step_f1(reference.recommended_actions, prediction.recommended_actions),
        "policy_violation": policy_violation(prediction.model_dump()),
        "hallucination_heuristic": hallucination_heuristic(reference.slots, prediction.slots),
        "prediction": prediction.model_dump(),
    }


@app.post("/feedback", status_code=202)
def feedback(request: FeedbackRequest) -> dict[str, str]:
    path = Path(os.getenv("FEEDBACK_PATH", "data/interim/feedback.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock, path.open("a") as handle:
        handle.write(json.dumps(request.model_dump(mode="json")) + "\n")
    return {"status": "accepted"}
