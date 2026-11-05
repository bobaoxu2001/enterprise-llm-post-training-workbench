"""Create strict-JSON instruction-tuning examples from cleaned dialogues."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.schema import CleanDialogue, SFTExample, StructuredResponse, Turn

SYSTEM = "You are an enterprise support copilot. Return exactly one JSON object matching the requested schema; do not add markdown."


def conversation_text(turns: list[Turn]) -> str:
    return "\n".join(f"{turn.speaker.upper()}: {turn.text}" for turn in turns)


def _training_cut(dialogue: CleanDialogue) -> tuple[list[Turn], str]:
    """Stop before the first workflow action to avoid copying the answer from context."""
    action_index = next((index for index, turn in enumerate(dialogue.turns) if turn.action), len(dialogue.turns))
    history = dialogue.turns[:action_index]
    future = dialogue.turns[action_index:]
    response = next((turn.text for turn in future if turn.speaker == "agent"), "I can help with that request.")
    return history, response


def _grounded_slots(dialogue: CleanDialogue, history: list[Turn]) -> dict:
    text = " ".join(turn.text.lower() for turn in history)
    grounded = {}
    for key, value in dialogue.slots.items():
        values = value if isinstance(value, list) else [value]
        if any(str(item).lower() in text or f"<{key}>" in text for item in values):
            grounded[key] = value
    return grounded


def make_example(dialogue: CleanDialogue) -> SFTExample:
    history, next_agent_response = _training_cut(dialogue)
    actions = [turn.action for turn in dialogue.turns if turn.action]
    target = StructuredResponse(
        intent=dialogue.intent,
        slots=_grounded_slots(dialogue, history),
        recommended_actions=list(dict.fromkeys(actions)),
        policy_rationale=f"Use the approved {dialogue.flow} workflow and only rely on details present in the conversation.",
        agent_response=next_agent_response,
    )
    prompt = (
        "Task: analyze the support conversation and return strict JSON with keys intent, slots, recommended_actions, policy_rationale, and agent_response.\n"
        f"Policy context: {dialogue.policy_context}\nConversation:\n{conversation_text(history)}"
    )
    response = target.model_dump_json()
    return SFTExample(
        id=dialogue.dialogue_id,
        prompt=prompt,
        response=response,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        metadata={"source": dialogue.source, "split": dialogue.source_split, "flow": dialogue.flow, "intent": dialogue.intent},
    )


def run(input_path: Path, output_path: Path) -> int:
    rows = [make_example(CleanDialogue.model_validate_json(line)) for line in input_path.read_text().splitlines() if line.strip()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/dialogues.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/sft_train.jsonl"))
    args = parser.parse_args()
    print(f"wrote {run(args.input, args.output)} SFT examples")


if __name__ == "__main__":
    main()
