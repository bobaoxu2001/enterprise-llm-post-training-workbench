import json

import pytest


@pytest.fixture
def raw_record() -> dict:
    return {
        "convo_id": 42,
        "scenario": {
            "flow": "product_defect",
            "subflow": "refund_status",
            "personal": {"customer_name": "Private Name", "member_level": "gold"},
            "order": {"order_id": "1234567890", "payment_method": "card"},
        },
        "delexed": [
            {"speaker": "customer", "text": "Where is my refund?", "targets": ["refund_status", None, None, [], -1]},
            {"speaker": "action", "text": "Purchase validation in progress", "targets": ["refund_status", "take_action", "validate-purchase", ["1234567890"], -1]},
            {"speaker": "agent", "text": "Your refund is being processed.", "targets": ["refund_status", "retrieve_utterance", None, [], 1]},
        ],
    }


@pytest.fixture
def valid_response() -> str:
    return json.dumps(
        {
            "intent": "refund_status",
            "slots": {"order_id": "1234567890"},
            "recommended_actions": ["validate-purchase"],
            "policy_rationale": "Verify purchase first.",
            "agent_response": "I will check that refund.",
        }
    )
