"""Stable prompt contract used by offline eval and online serving."""

OUTPUT_SCHEMA = '{"intent":"...","slots":{},"recommended_actions":[],"policy_rationale":"...","agent_response":"..."}'


def build_prompt(conversation: str, policy_context: str = "") -> str:
    return (
        "Analyze this enterprise support conversation. Use only grounded details. "
        f"Return strict JSON in this shape: {OUTPUT_SCHEMA}\n"
        f"Policy context: {policy_context or 'Follow approved workflow and verify before actions.'}\n"
        f"Conversation:\n{conversation}"
    )
