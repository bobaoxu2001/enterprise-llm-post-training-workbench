"""Strict-JSON generation with a deterministic local mock backend."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from src.data.schema import PredictionResponse, StructuredResponse
from src.inference.adapter_loader import load_model
from src.inference.prompt_templates import build_prompt


def _mock_predict(conversation: str, policy_context: str) -> StructuredResponse:
    text = conversation.lower()
    rules = [
        ("refund", "refund_status", ["pull-up-account", "validate-purchase"]),
        ("return", "return_size", ["pull-up-account", "validate-purchase"]),
        ("promo", "timing", ["search-faq", "select-faq"]),
    ]
    intent, actions = "general_support", ["clarify-request"]
    for keyword, candidate, workflow in rules:
        if keyword in text:
            intent, actions = candidate, workflow
            break
    slots: dict[str, Any] = {}
    order = re.search(r"\b\d{8,12}\b", conversation)
    if order:
        slots["order_id"] = order.group(0)
    return StructuredResponse(
        intent=intent,
        slots=slots,
        recommended_actions=actions,
        policy_rationale="Verify identity and required fields before taking workflow actions; use only conversation-grounded details.",
        agent_response="I can help with that. I’ll verify the required details before taking the next approved action.",
    )


def generate_prediction(conversation: str, policy_context: str = "", variant: str = "baseline") -> PredictionResponse:
    started = time.perf_counter()
    if os.getenv("INFERENCE_BACKEND", "mock") == "mock":
        result = _mock_predict(conversation, policy_context)
    else:
        model, tokenizer = load_model(variant)
        inputs = tokenizer(build_prompt(conversation, policy_context), return_tensors="pt").to(model.device)
        output = model.generate(**inputs, max_new_tokens=400, do_sample=False)
        decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        result = StructuredResponse.model_validate(json.loads(decoded))
    return PredictionResponse(**result.model_dump(), latency_ms=round((time.perf_counter() - started) * 1000, 3))
