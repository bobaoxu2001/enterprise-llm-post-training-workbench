from src.data.build_preference_dataset import make_pair
from src.data.build_sft_dataset import make_example
from src.data.clean_dialogues import normalize_record


def test_preference_pair_differs_and_has_reason(raw_record: dict) -> None:
    pair = make_pair(make_example(normalize_record(raw_record)), variant=3)
    assert pair.chosen != pair.rejected
    assert pair.rejection_reason == "policy_violation"


def test_all_rejection_transforms_are_valid_json(raw_record: dict) -> None:
    example = make_example(normalize_record(raw_record))
    reasons = {make_pair(example, variant=index).rejection_reason for index in range(6)}
    assert reasons == {
        "wrong_intent",
        "missing_required_slots",
        "wrong_action_order",
        "policy_violation",
        "hallucinated_customer_detail",
        "overly_verbose_response",
    }
