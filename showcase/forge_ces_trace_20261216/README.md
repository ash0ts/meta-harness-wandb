# Meta-Harness: CES EvalTables & Agent Lens Diagnostics Study (`forge_ces_trace_20261216`)

Unified canonical-wrapper replication and extension of Stanford's [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness) text-classification harness optimizer on CoreWeave Forge (`openai/gpt-oss-120b` solver at `temperature=0.0`, `zai-org/GLM-5.3` proposer, 2 iterations × 3 validated Python `MemorySystem` modules per iteration, 30,000-character memory cap, domain-agnostic AST gates).

## Contents

- `research_contract.json`: Pre-committed protocol, model endpoints, budget caps, and primary comparisons.
- `run_ces_trace_study.py`: Study runner with live CoreWeave Evaluations (`wandb.EvalTable(..., backend="ces")`) validation readback (`inspect_ces_eval_diff`) and CoreWeave Agent Lens validation span telemetry (`inspect_agent_lens_spans`).
- `export_public_ces_forge.py`: Exports all 7 unified canonical arms (`0-shot`, `5-shot`, `30k-char fewshot_all`, `Meta-Harness scorecard-only`, `Meta-Harness CES + Agent Lens`, `Adaptive 3-then-2`, `Parallel 5-vote`) to public `wandb/meta-harness-forge-controls` with native `eval-table-ces` tables and Agent Lens traces.
- `candidates/`: All 6 AST-verified Python `MemorySystem` modules synthesized by `GLM-5.3` with CES `EvalTables` + Agent Lens observability (`coverage_fill_retrieval.py` selected on validation at `51.78%` vs. `43.33%` for `fewshot_all`).
- `results/summary.json` & `results/public_ces_forge_export.json`: Reconciled validation search trajectories, 412-task MCE test results, 100-task untouched `FiNER` SEC XBRL transfer results, and verified CES `evaluation_version_id`s.
- `analysis.zip`: Self-contained standard-library verification bundle (`python3 reproduce_part3_ces_study.py`).
