import pytest

from src.data import build_preference_dataset, build_sft_dataset
from src.data.clean_dialogues import normalize_record
from src.data.jsonl import read_rows, write_rows
from src.data.schema import SFTExample


def test_holdouts_stay_out_of_training(raw_record, tmp_path):
    source, target, pairs = (tmp_path / name for name in ("source", "sft", "pairs"))
    write_rows(source, (normalize_record({**raw_record, "source_split": split}) for split in ("train", "dev", "test")))
    assert build_sft_dataset.run(source, target) == 1
    assert [row.metadata["split"] for row in read_rows(target, SFTExample)] == ["train"]
    assert build_preference_dataset.run(target, pairs) == 1
    old = pairs.read_bytes()
    assert build_sft_dataset.run(source, target, split="dev") == 1
    with pytest.raises(ValueError, match="training"):
        build_preference_dataset.run(target, pairs)
    assert pairs.read_bytes() == old


def test_failed_rebuild_does_not_publish_truncated_data(tmp_path, raw_record):
    source, target = tmp_path / "source", tmp_path / "target"
    target.write_text("original")
    for text in ("", normalize_record(raw_record).model_dump_json() + "\nbad json"):
        source.write_text(text)
        with pytest.raises(ValueError):
            build_sft_dataset.run(source, target)
        assert set(tmp_path.iterdir()) == {source, target}
        assert target.read_text() == "original"
