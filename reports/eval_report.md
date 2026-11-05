# Evaluation report

> Evidence status: **mock backend**, 3 ABCD-derived examples. Mock results validate the harness; they are not fine-tuning claims.

## Metric comparison

| Model | Intent acc. | Slot F1 | Action EM | Action F1 | JSON valid | Policy violation | Hallucination | Latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | 0.000 | 0.080 |
| sft | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | 0.000 | 0.025 |
| dpo | 0.667 | 0.000 | 0.333 | 0.689 | 1.000 | 0.000 | 0.000 | 0.022 |

Slot-reference coverage is **0.0%**. Slot F1 is reported as 0 when no example at the leakage-safe cut contains a grounded slot; it must not be read as a model failure or success.

## Example wins

- `3592`: recovered intent `return_size` with strict JSON output.
- `9489`: recovered intent `refund_status` with strict JSON output.

## Example failures

- `3695`: expected `timing_4`, predicted `timing`.
- `3695`: expected `timing_4`, predicted `timing`.

## Deployment gate

- **baseline**: FAIL (all configured checks)
- **sft**: FAIL (all configured checks)
- **dpo**: FAIL (all configured checks)

## Error taxonomy

- Intent boundary errors: similar support flows collapse into broad keyword rules.
- Slot omissions: the smoke backend extracts order IDs only.
- Workflow ordering errors: actions require policy-specific validation beyond lexical matching.

## Recommended next experiments

1. Run baseline Qwen3 generation and freeze this eval set before tuning.
2. Train SFT with three seeds; compare bootstrap confidence intervals, not a single score.
3. Add human-reviewed preference pairs focused on policy boundaries before DPO.
4. Gate deployment on JSON validity, policy violations, and slice-level regressions.
