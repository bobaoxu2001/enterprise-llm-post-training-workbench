# Model card: enterprise support post-training adapters

## Status

This repository contains **training-ready SFT and DPO pipelines**, plus a CPU-safe mocked evaluation run. No fine-tuned checkpoint is claimed or committed. Metrics labeled `mock backend` validate contracts and reporting only; they are not evidence of model quality.

## Intended use

- Assist a support agent by predicting intent, grounded slots, workflow actions, a policy rationale, and a proposed response.
- Compare a base open-weight model with customer-domain LoRA adapters behind a fixed evaluation contract.
- Demonstrate an adapter-only deployment pattern inside a customer-controlled environment.

The system is not designed for autonomous refunds, account changes, authentication decisions, or other irreversible actions.

## Data

ABCD v1.1 is treated as simulated enterprise support data. The cleaner removes direct personal fields from scenario slots and redacts known fictional identifiers from dialogue text and action arguments. The checked-in processed fixture has three official sample conversations and is too small for training claims.

## Training recipe

- Base model: `Qwen/Qwen3-0.6B` (configurable fallback: `HuggingFaceTB/SmolLM2-360M`)
- SFT: PEFT LoRA, optional 4-bit loading on supported CUDA systems
- Preference optimization: TRL DPOTrainer over deterministic, auditable rejection transforms
- Reproducibility: YAML configs, fixed dataset artifacts, JSONL telemetry, saved adapters

## Evaluation and release policy

Promotion requires frozen holdout evaluation, strict JSON validity, intent and slot quality, ordered action metrics, policy violation and hallucination heuristics, latency, slice review, and human sign-off. Heuristics are triage signals—not safety proofs.

## Known limitations

- No real customer data, production traffic, full GPU run, human preference study, or external red-team result is included.
- Scenario-derived slots may reveal answers unavailable in the dialogue; production evals must separate extractable from latent labels.
- Mock generation is deterministic plumbing validation only.
- Keyword policy and hallucination checks miss semantic violations.

## Ownership

The customer owns data access, policy approval, release thresholds, and feedback retention. The ML team owns reproducible training, evaluation evidence, adapter lineage, and rollback artifacts.
