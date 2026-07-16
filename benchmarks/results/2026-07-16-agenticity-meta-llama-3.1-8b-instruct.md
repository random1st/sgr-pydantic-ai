# Stateful incident agenticity diagnostic

- Timestamp: 2026-07-16T21:20:13.792382+00:00
- Model: `meta-llama-3.1-8b-instruct`
- Suite: `stateful-incident-agenticity@1`
- Cases: 3; repetitions: 1
- Comparison block complete: `true`
- Reasoning policy: `not-applicable`

| Arm | Strict pass | Answer | State | Scope | Grounded | Post-check | Mean tools | Infra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pydantic-sgr-native | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 9.00 | 0 |
| pydantic-sgr-text | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 5.00 | 0 |
| pydantic-tool-calling | 0/3 | 1/3 | 0/3 | 2/3 | 0/3 | 0/3 | 8.33 | 0 |
| upstream-sgr | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0.00 | 0 |

## Cases

- `port_drift`: reconcile contradictory runtime, deployment, log, and draft evidence.
- `retry_storm`: preserve retries while repairing unstable idempotency; recover from one retryable checker error.
- `route_shadow`: diagnose first-match route shadowing and make a minimal ordering repair.

A strict pass requires the exact terminal answer, a correct final virtual workspace, no collateral changes, evidence before the first successful write, and a complete passing check after the last write.

## Interpretation limits

- This is a bounded incident diagnostic, not a statistical or causal proof that SGR is better.
- The arms differ by protocol bundle: native schema transitions, prompted JSON, function tools, or upstream SGR.
- Repetitions measure stability on the same cases; they do not create task diversity.
- Upstream runs last, and no protocol-specific cold/warm split is measured; latency is diagnostic only.
- Upstream 0.7.1 does not expose completion usage through this adapter, so token-cost comparisons are invalid.
- Results apply only to the recorded model file, engine, load configuration, prompts, schemas, and budgets.

Full tool traces, final virtual files, errors, execution order, source identity, and model metadata are stored in the adjacent JSON artifact.
