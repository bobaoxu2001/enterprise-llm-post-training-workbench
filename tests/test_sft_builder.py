import json

from src.data.build_sft_dataset import make_example
from src.data.clean_dialogues import normalize_record


def test_sft_target_is_strict_json(raw_record: dict) -> None:
    example = make_example(normalize_record(raw_record))
    target = json.loads(example.response)
    assert set(target) == {"intent", "slots", "recommended_actions", "policy_rationale", "agent_response"}
    assert example.messages[-1]["role"] == "assistant"
    assert "Your refund is being processed" not in example.prompt
    assert target["agent_response"] == "Your refund is being processed."
    assert target["slots"] == {}
