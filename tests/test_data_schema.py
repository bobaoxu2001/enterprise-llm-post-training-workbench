import pytest
from pydantic import ValidationError

from src.data.schema import StructuredResponse, Turn


def test_structured_response_rejects_extra_fields(valid_response: str) -> None:
    assert StructuredResponse.model_validate_json(valid_response).intent == "refund_status"
    with pytest.raises(ValidationError):
        StructuredResponse.model_validate({"intent": "x", "slots": {}, "recommended_actions": [], "policy_rationale": "ok", "agent_response": "ok", "secret": "no"})


def test_turn_normalizes_whitespace() -> None:
    assert Turn(speaker="agent", text="  hello   there ").text == "hello there"
