# Unconfounded K = 3 Multi-Seed Meta-Harness Study (`forge_clean_ab_20261216`)

This directory contains the pre-committed `K = 3` multi-seed A/B replication and blind `Banking77-200` transfer study on CoreWeave Forge (`zai-org/GLM-5.3` proposer, `openai/gpt-oss-120b` frozen solver).

## Layout

- `PROTOCOL.md`: Pre-committed contract (identical zero-hint proposer prompt across both arms, `K = 3` trajectories per arm, 2 rounds x 3 validated `MemorySystem` modules = 36 candidate harnesses, plus held-out `MCE-412`, unseen `FiNER-100`, and blind `Banking77-200`).
- `run_clean_multiseed_study.py`: Full multi-seed runner with live `wandb.EvalTable(..., backend="ces")` (`coreweave_evaluations` readback) and raw `Agent Lens` solver span summaries.
- `export_public_clean_ab.py`: Publishes runs, `eval-table-ces` versions, saved Workspace view (`?nw=lbuqktyy7s9`), and 12 unconfounded `Agent Lens` proposer conversations to public `wandb/meta-harness-forge-controls` (`USER_READ`).
- `candidates/`: All 36 generated Python `MemorySystem` modules (`score_s{1..3}_r{1..2}_*` and `ces_a_s{1..3}_r{1..2}_*`).
- `results/summary.json`: Reconciled validation trajectories, split-overlap audit (`train ∩ test = 0` on all 5 datasets; `MCE-411` deduplicated sensitivity check), `K = 3` means/SDs, rule-guided `K = 1` comparators, and 10,000-draw paired seed-averaged bootstrap intervals.
- `analysis.zip`: Offline standard-library verification bundle (`python3 reproduce.py` and `python3 reproduce_clean_multiseed.py`).
