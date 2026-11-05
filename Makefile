.PHONY: setup data data-full audit-data build-sft build-preferences train-sft-smoke train-dpo-smoke eval serve test lint format

setup:
	python3 -m venv .venv
	.venv/bin/pip install -e '.[dev]'

data:
	python3 -m src.data.download_abcd --sample
	python3 -m src.data.clean_dialogues
	python3 -m src.data.audit_report

data-full:
	python3 -m src.data.download_abcd
	python3 -m src.data.clean_dialogues --input data/raw/abcd_v1.1.json
	python3 -m src.data.audit_report

audit-data:
	python3 -m src.data.clean_dialogues
	python3 -m src.data.audit_report

build-sft:
	python3 -m src.data.build_sft_dataset

build-preferences:
	python3 -m src.data.build_preference_dataset

train-sft-smoke:
	python3 -m src.training.train_sft --smoke

train-dpo-smoke:
	python3 -m src.training.train_dpo --smoke

eval:
	INFERENCE_BACKEND=mock python3 -m src.evals.compare_models
	python3 -m src.evals.report
	python3 -m src.training.diagnostics --eval-results reports/eval_results.json

serve:
	INFERENCE_BACKEND=$${INFERENCE_BACKEND:-mock} uvicorn src.api.main:app --host 0.0.0.0 --port 8000

test:
	pytest

lint:
	ruff check .

format:
	ruff format .
