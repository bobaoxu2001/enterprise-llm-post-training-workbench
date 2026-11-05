import json

from src.data.clean_dialogues import clean_records, load_records, normalize_record


def test_cleaner_deidentifies_direct_personal_fields(raw_record: dict) -> None:
    dialogue = normalize_record(raw_record)
    assert "customer_name" not in dialogue.slots
    assert dialogue.slots["order_id"] == "1234567890"
    assert dialogue.turns[1].action == "validate-purchase"
    assert "Private Name" not in " ".join(turn.text for turn in dialogue.turns)


def test_cleaner_audits_malformed_and_duplicates(raw_record: dict) -> None:
    rows, report = clean_records([raw_record, raw_record, {"bad": "row"}])
    assert len(rows) == 1
    assert report["duplicate_conversations"] == 1
    assert report["malformed_count"] == 1


def test_full_abcd_split_mapping_is_flattened(raw_record: dict, tmp_path) -> None:
    path = tmp_path / "abcd.json"
    path.write_text(json.dumps({"train": [raw_record], "dev": [raw_record], "test": []}))
    assert [row["source_split"] for row in load_records(path)] == ["train", "dev"]
