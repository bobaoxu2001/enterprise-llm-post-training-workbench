# Enterprise LLM Post-training Workbench

**A reproducible path from customer-like support conversations to SFT data, DPO preferences, LoRA adapters, release-gated evaluation, and a deployable FastAPI service.**

> Evidence boundary: the checked-in artifacts are generated from three official, deidentified ABCD sample conversations with a deterministic mock inference backend. They prove that the pipeline, schemas, metrics, reports, API, and diagnostics execute on CPU. They do **not** claim that Qwen was fine-tuned or that an adapter improved model quality. Full SFT/DPO scripts are implemented for a GPU run.

## The customer problem

An enterprise support model cannot be judged by fluent prose alone. It has to infer the right workflow, extract only grounded details, order actions correctly, follow policy, return a machine-readable contract, and remain deployable inside the customer's trust boundary.

This repo treats post-training as an engineering system—not a single notebook:

- transforms raw dialogues into validated, deidentified JSONL;
- creates leakage-aware SFT examples and auditable chosen/rejected pairs;
- fine-tunes open-weight models with LoRA/QLoRA and TRL;
- compares baseline, SFT, and DPO variants behind the same harness;
- diagnoses bad data, loss spikes, imbalance, duplicates, and regressions;
- serves versioned adapters through a strict FastAPI contract;
- separates smoke evidence from real training and deployment claims.

## Architecture

```mermaid
flowchart LR
    A["Official ABCD data"] --> B["Validate, redact, deduplicate"]
    B --> C["SFT JSONL"]
    C --> D["LoRA or QLoRA SFT"]
    C --> E["Auditable rejection transforms"]
    E --> F["DPO preference JSONL"]
    D --> G["DPO adapter training"]
    D --> H["Frozen evaluation harness"]
    G --> H
    I["Base model"] --> H
    H --> J{"Release gates"}
    J -->|pass and human approval| K["FastAPI in VPC or on-prem"]
    J -->|fail| L["Error analysis and next experiment"]
    K --> M["Feedback and monitoring"]
    M --> B
```

## Dataset and data contract

The primary source is ASAPP Research's official [Action-Based Conversations Dataset](https://github.com/asappresearch/abcd), which contains more than 10,000 human-to-human dialogues, 55 intents, workflow actions, and policy-constrained scenarios. ABCD is used here as a simulated enterprise customer's support corpus.

The loader accepts both the three-record preview list and the full `train`/`dev`/`test` mapping. Cleaning performs Pydantic validation, known-identifier redaction, direct-sensitive-slot removal, normalization, malformed-row capture, and content-level deduplication. It records missing fields, dialogue lengths, intent counts, action-sequence counts, malformed examples, and duplicate counts.

The SFT builder cuts context before the first workflow action. That prevents the target agent answer and action sequence from simply appearing in the prompt. Scenario slots are included only when their values or placeholders occur in the visible history.

The target contract is strict JSON:

```json
{
  "intent": "refund_status",
  "slots": {"order_id": "1234567890"},
  "recommended_actions": ["pull-up-account", "validate-purchase"],
  "policy_rationale": "Verify the purchase before checking refund status.",
  "agent_response": "I can check that after I verify the order."
}
```

Preference pairs apply one explainable rejection transform per example: wrong intent, missing slot, wrong action order, policy violation, hallucinated detail, or excessive verbosity. Both chosen and rejected payloads must still satisfy the output schema. These synthetic negatives are bootstrapping data, not a substitute for customer or annotator preferences.

## Training design

The default base model is `Qwen/Qwen3-0.6B`; `HuggingFaceTB/SmolLM2-360M` is documented as a smaller alternative. `train_sft.py` uses Transformers, TRL `SFTTrainer`, and PEFT LoRA, enabling NF4 4-bit loading when a compatible CUDA environment is available. `train_dpo.py` uses TRL `DPOTrainer`, requires the SFT adapter, and saves the preference-optimized continuation as a separately versioned adapter artifact.

Both paths are config-driven and save:

- adapter weights under `artifacts/adapters/`;
- trainer telemetry under `reports/training_runs/`;
- loss curves under `reports/figures/`;
- diagnostics for spikes, long/corrupt/duplicate examples, imbalance, and baseline regressions.

CPU smoke mode validates data and telemetry contracts without importing or downloading the training stack. Its synthetic loss sequence is explicitly labeled `optimizer_executed: false`.

### Full GPU run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,train]'
make data-full build-sft build-preferences
python -m src.training.train_sft --config configs/sft.yaml
python -m src.training.train_dpo --config configs/dpo.yaml
INFERENCE_BACKEND=model make eval
```

Before comparing adapters, pin the model revision and dataset hash, hold out a frozen test split, set seeds, and repeat runs. The tiny checked-in fixture is intentionally insufficient for optimization.

## Evaluation methodology

The harness runs the same examples through `baseline`, `sft`, and `dpo` routes and records per-example traces. Metrics cover:

- intent accuracy;
- slot micro-F1 over key/value pairs;
- ordered action exact match and position-aware step F1;
- strict JSON validity;
- transparent policy-phrase and unsupported-slot heuristics;
- latency and tokens per second;
- optional ROUGE-L for TweetSumm-style experiments.

Invalid generations are counted as failures instead of crashing the evaluation. Thresholds in `configs/eval.yaml` apply minimums to quality metrics and maximums to violation rates. Passing thresholds is necessary but not sufficient: policy-owner and human slice review remain required.

### Checked-in smoke result

| Variant | Intent accuracy | Slot F1 | Action EM | Action F1 | JSON valid | Policy violation | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | FAIL |
| SFT route | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | FAIL |
| DPO route | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | FAIL |

All three rows use the same rule-based mock backend; adapter routes do not imply distinct trained models here. The failed gate is the correct result. See the generated [evaluation report](reports/eval_report.md), [data audit](reports/data_quality_report.md), and [model card](reports/model_card.md).

![Intent distribution](reports/figures/intent_distribution.png)

![SFT smoke diagnostics](reports/training_runs/sft_smoke_loss.png)

## API

Start the dependency-light backend:

```bash
make serve
```

```bash
curl -s http://localhost:8000/health

curl -s http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{
    "conversation": "Where is my refund for order 1234567890?",
    "policy_context": "Verify purchase before checking status.",
    "model_variant": "baseline"
  }'
```

Endpoints:

- `GET /health` reports backend readiness;
- `POST /predict` validates the request and strict structured response;
- `POST /evaluate-one` scores a prediction against an explicit reference;
- `POST /feedback` appends a validated feedback event to a configurable local path.

Set `INFERENCE_BACKEND=model` to load the base model and requested PEFT adapter. Missing adapters fail closed rather than silently falling back to the baseline.

## Run locally

```bash
make setup
make data
make audit-data
make build-sft
make build-preferences
make train-sft-smoke
make train-dpo-smoke
make eval
make test
make lint
make format
```

`make data` downloads the official three-conversation sample. `make data-full` downloads the full ABCD release. Raw upstream files are gitignored because they include fictional personal attributes; curated processed evidence is checked in.

Docker:

```bash
cp .env.example .env
docker compose up --build
```

The default image serves the mock backend and does not bundle model weights. For a real deployment, build a GPU-aware image, pin model and adapter revisions, mount weights read-only, and provision the service inside the approved network boundary.

## Repository map

```text
configs/                 model, SFT, DPO, and evaluation controls
data/                    raw (ignored), interim, processed, preference JSONL
src/data/                download, redaction, validation, audit, builders
src/training/            SFT, DPO, callbacks, diagnostics
src/evals/               task metrics, comparison harness, report renderer
src/inference/           prompt contract, lazy model and adapter loading
src/api/                 FastAPI service
notebooks/               thin analysis views over reproducible artifacts
reports/                 model card, eval evidence, deployment playbook
tests/                   dependency-light unit and API contract tests
```

## Cloud, VPC, and on-prem considerations

The recommended enterprise shape keeps the base model, customer adapter, prompts, traces, and feedback within the customer-controlled boundary. Package adapters separately from immutable base weights; route by an allowlisted tenant/model version; use workload identity and encrypted object storage; redact logs; and keep feedback retention shorter than training-data retention where possible.

Promotion should proceed from offline replay to shadow mode to agent-assist. No generated action should directly trigger an irreversible system side effect. Keep the previous adapter warm so routing can roll back without rebuilding the service. The detailed checklist lives in the [customer deployment playbook](reports/customer_deployment_playbook.md).

## Why this maps to Forward Deployed LLM Post-training work

| Role signal | Concrete evidence in this repo |
|---|---|
| Customer data translation | ABCD ingestion, validation, deidentification, quality audit, and strict schemas |
| Hands-on post-training | Real TRL SFT/DPO entry points with PEFT LoRA/QLoRA and adapter outputs |
| Preference optimization | Six auditable rejection classes and schema-valid DPO records |
| Evaluation judgment | Frozen comparative contract, failure-tolerant parsing, slice traces, gates, and honest mock provenance |
| Training debugging | JSONL telemetry, loss charts, spike/overfit flags, imbalance, duplicate, and regression checks |
| Production delivery | Lazy adapter loading, FastAPI contracts, Docker, feedback capture, CI, and rollback playbook |
| Enterprise trust | Fail-closed adapters, explicit data boundary, human approval, and no false deployment or training claims |

## Limitations and next experiments

1. Audit label leakage on the full ABCD corpus. The SFT builder defaults to train (including demo samples). Use `python -m src.data.build_sft_dataset --split dev` and `--split test` for separate evaluation files. The DPO builder rejects missing or non-training split metadata. Empty or invalid builds fail without replacing an existing JSONL file.
2. Establish a true Qwen baseline on frozen examples, then run SFT across at least three seeds.
3. Replace deterministic negatives with policy-owner and support-agent preferences; measure inter-annotator agreement before DPO.
4. Add semantic policy judges only after calibrating them against human labels; retain the transparent heuristics as a backstop.
5. Stress test long contexts, adversarial prompt injection, multilingual queues, latency, and adapter isolation on target hardware.

TweetSumm is intentionally not wired into the default path: summarization is optional and should not distract from the action- and policy-centric ABCD evaluation. `eval_summary.py` provides a dependency-light ROUGE-L hook when that experiment is justified.
