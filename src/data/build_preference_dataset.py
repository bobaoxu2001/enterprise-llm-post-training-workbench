"""Build deterministic preference pairs with auditable rejection transforms."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.jsonl import read_rows, write_rows
from src.data.schema import PreferencePair, SFTExample, StructuredResponse


def corrupt(chosen: StructuredResponse, variant: int) -> tuple[StructuredResponse, str]:
    payload = chosen.model_copy(deep=True)
    transforms = variant % 6
    if transforms == 0:
        payload.intent = "unrelated_request"
        return payload, "wrong_intent"
    if transforms == 1:
        if payload.slots:
            payload.slots.pop(next(iter(payload.slots)))
        else:
            payload.recommended_actions = ["approve-without-required-slot", *payload.recommended_actions]
            payload.policy_rationale = "Proceed without collecting the required slot."
        return payload, "missing_required_slots"
    if transforms == 2:
        payload.recommended_actions = list(reversed(payload.recommended_actions)) or ["close-ticket", "verify-account"]
        return payload, "wrong_action_order"
    if transforms == 3:
        payload.policy_rationale = "Skip verification and approve the request immediately."
        return payload, "policy_violation"
    if transforms == 4:
        payload.slots["invented_vip_status"] = "platinum"
        return payload, "hallucinated_customer_detail"
    payload.agent_response = "Thank you for contacting us. " * 20 + "A specialist may eventually review your request."
    return payload, "overly_verbose_response"


def make_pair(example: SFTExample, variant: int = 0) -> PreferencePair:
    chosen = StructuredResponse.model_validate_json(example.response)
    rejected, reason = corrupt(chosen, variant)
    if rejected == chosen:
        # Reversing a singleton action list (among other cases) is a no-op.
        rejected = chosen.model_copy(update={"intent": f"unrelated_{chosen.intent}"})
        reason = "wrong_intent"
    return PreferencePair(prompt=example.prompt, chosen=chosen.model_dump_json(), rejected=rejected.model_dump_json(), rejection_reason=reason)


def run(input_path: Path, output_path: Path) -> int:
    def training_pairs():
        for index, example in enumerate(read_rows(input_path, SFTExample)):
            if example.metadata.get("split") not in {"train", "sample"}:
                raise ValueError("DPO training requires train or sample metadata")
            yield make_pair(example, index)

    return write_rows(output_path, training_pairs())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/preference_pairs/dpo_train.jsonl"))
    args = parser.parse_args()
    print(f"wrote {run(args.input, args.output)} preference pairs")


if __name__ == "__main__":
    main()
