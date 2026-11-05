# Customer deployment playbook

## 1. Establish the boundary

Deploy inside the customer's VPC or on-prem environment when conversation data cannot leave the trust boundary. The default architecture sends only prompts to a locally hosted base model and mounts a small adapter artifact. No production connector is included in this portfolio repo.

Classify data before ingestion, minimize fields, redact direct identifiers, encrypt storage and transport, restrict service identities, and define retention for raw conversations, evaluation traces, and feedback separately. ABCD contains fictional customer attributes; the same pipeline is not automatically sufficient for regulated production data.

## 2. Build an adapter with lineage

Record the base model revision, data snapshot hash, code commit, config, random seed, package lock, hardware, and adapter checksum. Keep the base model immutable and deploy customer-specific LoRA weights as a separately versioned artifact. Never mix adapters or feedback across tenants.

## 3. Enforce the evaluation gate

Freeze a representative holdout before tuning. Compare baseline, SFT, and DPO candidates on global metrics and high-risk slices. The example thresholds in `configs/eval.yaml` are placeholders requiring customer approval. Promotion also requires:

- JSON schema and action allowlist validation
- policy-owner review of failures and adversarial cases
- privacy and security review
- latency and capacity test on target hardware
- documented human-override workflow

## 4. Release safely

Start in shadow mode, then agent-assist with no autonomous side effects. Canary by tenant or queue. Log model and adapter versions, schema failures, abstentions, action disagreement, latency, and user feedback without retaining unnecessary prompt content.

## 5. Monitor

Track intent and slot drift, action-sequence disagreement, policy violation alerts, unsupported-slot rate, JSON failures, p50/p95 latency, tokens per second, abstention, override rate, and feedback by workflow. Investigate slices—not only global averages.

## 6. Roll back

Keep the prior adapter warm and make routing configuration reversible without rebuilding the image. Roll back on gate breach, schema regression, elevated override rate, privacy incident, or material latency degradation. Preserve the failed version and evidence for incident review; do not silently overwrite it.
