# 24-Run Meta-Harness Controlled Study + 18-Script Paired Backfill (`forge_phd_factorial_20261218`)

4-setup, 6-run-per-setup extension of Stanford's [Meta-Harness](https://arxiv.org/abs/2603.28052) text-classification benchmark (`GLM-5.3` writing Python `MemorySystem` modules up to 30,000 characters for frozen `gpt-oss-120b` at `temperature=0.0`), plus a direct 18-script paired `BudgetBackfillWrapper` test.

## Live Public Data

- **Forge Workspace (39 runs + row-level CES `EvalTables` + 2x2 summary bar plots):** [meta-harness-forge-controls?nw=sqx08s772o0](https://forge.coreweave.com/wandb/wandb/meta-harness-forge-controls?nw=sqx08s772o0)
- **Agent Lens proposer conversations (`mh-k6-{acc,evaltables,traces,rule}-s{1..6}-r{1..2}`):** e.g. [Row errors + traces · Run 4 · Round 2](https://forge.coreweave.com/agent-lens/wandb/meta-harness-forge-controls/conversations/mh-k6-traces-s4-r2) and [Row errors + traces + 1 Backfill Rule · Run 1 · Round 2](https://forge.coreweave.com/agent-lens/wandb/meta-harness-forge-controls/conversations/mh-k6-rule-s1-r2)

## Contents

- `research_contract.json`: Pre-registered protocol (`SHA-256` prefix `9ab476ff2392`).
- `run_phd_factorial_study.py`: Runs all 24 coding-agent search runs (144 validated Python candidate scripts across 4 setups) + held-out evaluations across MCE-412, unseen FiNER-100, and unseen Banking77-200 + paired `BudgetBackfillWrapper` evaluations across all 18 scripts written without the backfill rule.
- `analyze_phd_factorial.py`: Computes exact two-sample run permutations (`C(12,6) = 924`), exact 18-script paired sign-flip permutations (`2^18 = 262,144`), exact McNemar tests, two-level nested (run + item) bootstrap confidence intervals, Holm-Bonferroni adjustments across 14 planned tests, between-run vs. test-item variance decomposition, statistical power curves, and label-coverage breakdowns.
- `export_public_phd_factorial.py`: Publishes all runs, `eval-table-ces` row-level tables, saved Forge Workspace view, and all 48 Agent Lens proposer conversations to public `wandb/meta-harness-forge-controls` (`USER_READ`).
- `candidates/`: All 144 submitted stdlib Python `MemorySystem` modules (`24 runs x 6 modules`).
- `results/summary.json`, `results/phd_statistics.json`, `results/public_phd_factorial_export.json`: Complete aggregate outputs and public URLs.
- `analysis.zip`: Self-contained stdlib-only offline verification archive (`unzip analysis.zip && python3 reproduce.py`).
