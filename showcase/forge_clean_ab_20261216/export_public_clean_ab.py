#!/usr/bin/env python3
"""Publish unconfounded K=3 multi-seed Meta-Harness runs, native CoreWeave Evaluations
(`wandb.EvalTable(..., backend='ces')` across MCE-412, FiNER-100, and blind Banking77-200),
saved Forge Workspace view (`Evaluation Tables` `eval-table-ces`), and unconfounded Agent Lens
proposer + solver traces to public `wandb/meta-harness-forge-controls` (`USER_READ`).
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import random
import re
import shlex
import string
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
PREV_CES_DIR = HERE.parent / "forge_ces_trace_20261216"

WBAGENT_SCRIPTS = Path(os.environ.get("WBAGENT_SCRIPTS_DIR", ""))
if str(WBAGENT_SCRIPTS) and WBAGENT_SCRIPTS.is_dir() and str(WBAGENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(WBAGENT_SCRIPTS))

ENTITY = "wandb"
PUBLIC_PROJECT = "meta-harness-forge-controls"
SNAPSHOT_ID = "mh-clean-k3-20261216"
WANDB_BASE_URL = "https://api.forge.coreweave.com"
CES_BASE_URL = "https://evaluations.wandb.ai"
TRACE_BASE_URL = "https://trace.wandb.ai"


def load_api_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    for candidate_env in [os.environ.get("WANDB_ENV_FILE", ""), str(Path.home() / ".env")]:
        if candidate_env and Path(candidate_env).exists():
            for line in Path(candidate_env).read_text().splitlines():
                name, sep, raw = line.strip().removeprefix("export ").partition("=")
                if sep and name.strip() == "WANDB_API_KEY":
                    tokens = shlex.split(raw, comments=True)
                    if len(tokens) == 1:
                        return tokens[0]
    raise RuntimeError("Set WANDB_API_KEY before running.")


def parse_iso_utc(s: str | None, fallback: dt.datetime | None = None) -> dt.datetime:
    if not s:
        return fallback or dt.datetime.now(dt.timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d


def forge_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname == "wandb.ai":
        return urllib.parse.urlunsplit(
            ("https", "forge.coreweave.com", "/wandb" + parsed.path, parsed.query, parsed.fragment)
        )
    if parsed.hostname == "forge.coreweave.com" and not parsed.path.startswith("/wandb/"):
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, "/wandb" + parsed.path, parsed.query, parsed.fragment)
        )
    return url


def run_gql_node_id(run_id: str) -> str:
    return base64.b64encode(f"Run:v1:{run_id}:{PUBLIC_PROJECT}:{ENTITY}".encode("utf-8")).decode("ascii")


def sha12(text: str) -> str:
    return hashlib.sha256((text or "").strip().lower().encode("utf-8")).hexdigest()[:12]


def ensure_public_project(api_key: str) -> dict[str, Any]:
    basic = base64.b64encode(f"api:{api_key}".encode()).decode()
    mut = {
        "query": """
        mutation UpsertPublicProject($entity: String!, $name: String!) {
          upsertModel(input: {
            entityName: $entity,
            name: $name,
            access: "USER_READ",
            description: "Unconfounded multi-seed Meta-Harness code search with CoreWeave Evaluations (CES EvalTables), Agent Lens trace diagnostics, context controls, and adaptive voting on CoreWeave Forge."
          }) {
            model { id internalId name access }
          }
        }
        """,
        "variables": {"entity": ENTITY, "name": PUBLIC_PROJECT},
    }
    req = urllib.request.Request(
        "https://api.wandb.ai/graphql",
        data=json.dumps(mut).encode(),
        headers={"Authorization": f"Basic {basic}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        res = json.loads(r.read().decode())
    model_info = (((res.get("data") or {}).get("upsertModel") or {}).get("model")) or {}
    if model_info.get("access") != "USER_READ":
        raise RuntimeError(f"Expected USER_READ on {ENTITY}/{PUBLIC_PROJECT}, got: {res}")
    return model_info


def verify_ces_version(api_key: str, scope_id: str, version_id: str, expected_rows: int) -> int:
    import coreweave_evaluations

    total = 0
    cursor: str | None = None
    with coreweave_evaluations.Client(base_url=CES_BASE_URL, api_key=api_key) as client:
        while True:
            page = client.eval_tables.versions.rows.list(
                version_id,
                namespace="wandb",
                scope_id=scope_id,
                limit=500,
                cursor=cursor if cursor else coreweave_evaluations.omit,
            )
            total += len(page.rows)
            if not page.next_cursor:
                break
            cursor = page.next_cursor
    if total != expected_rows:
        raise RuntimeError(f"CES readback mismatch on {version_id}: got {total}, expected {expected_rows}")
    return total


def _load_mce_rows(data_key: str, is_voting: bool = False) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for ds in ("USPTO", "Symptom2Disease", "LawBench"):
        if is_voting:
            ev = json.loads((PREV_CES_DIR / "state" / "mce_test" / f"voting__{ds}.json").read_text(encoding="utf-8"))[data_key]
        else:
            ev = json.loads((STATE_DIR / "mce_test" / f"{data_key}__{ds}.json").read_text(encoding="utf-8"))
        for r in ev["rows"]:
            merged.append({**r, "dataset": ds})
    return merged


def _load_finer_rows(data_key: str, is_voting: bool = False) -> list[dict[str, Any]]:
    if is_voting:
        return json.loads((PREV_CES_DIR / "state" / "finer_test" / "voting__FiNER.json").read_text(encoding="utf-8"))[data_key]["rows"]
    return json.loads((STATE_DIR / "finer_test" / f"{data_key}__FiNER.json").read_text(encoding="utf-8"))["rows"]


def _load_b77_rows(data_key: str) -> list[dict[str, Any]] | None:
    p = STATE_DIR / "b77_test" / f"{data_key}__Banking77.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["rows"]


def _summarize_mce_from_files(data_key: str, is_voting: bool = False) -> dict[str, Any]:
    per_ds = {}
    prompt_chars = []
    calls = []
    costs = 0.0
    walls = []
    for ds in ("USPTO", "Symptom2Disease", "LawBench"):
        if is_voting:
            ev = json.loads((PREV_CES_DIR / "state" / "mce_test" / f"voting__{ds}.json").read_text(encoding="utf-8"))[data_key]
        else:
            ev = json.loads((STATE_DIR / "mce_test" / f"{data_key}__{ds}.json").read_text(encoding="utf-8"))
        rows = ev["rows"]
        acc = sum(int(r["correct"]) for r in rows) / len(rows) * 100.0
        per_ds[ds] = round(acc, 2)
        prompt_chars.append(sum(float(r.get("prompt_chars", 0)) for r in rows) / len(rows))
        calls.extend(float(r.get("calls", r.get("calls_used", 1))) for r in rows)
        costs += float(ev.get("total_cost_usd", sum(float(r.get("cost_usd") or 0.0) for r in rows)))
        walls.extend(float(r.get("wall_s", r.get("latency_s", 0.0))) for r in rows)
    walls_sorted = sorted(walls)
    return {
        "macro_pct": round(sum(per_ds.values()) / 3.0, 2),
        "per_ds": per_ds,
        "mean_prompt_chars": round(sum(prompt_chars) / 3.0, 1),
        "calls_per_task": round(sum(calls) / len(calls), 2),
        "cost_usd": round(costs, 4),
        "p50_s": round(walls_sorted[int(0.50 * (len(walls_sorted) - 1))], 2),
        "p95_s": round(walls_sorted[int(0.95 * (len(walls_sorted) - 1))], 2),
    }


def _summarize_single(rows: list[dict[str, Any]]) -> dict[str, Any]:
    acc = sum(int(r["correct"]) for r in rows) / len(rows) * 100.0
    pchars = sum(float(r.get("prompt_chars", 0)) for r in rows) / len(rows)
    calls = sum(float(r.get("calls", r.get("calls_used", 1))) for r in rows) / len(rows)
    cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
    walls = sorted(float(r.get("wall_s", r.get("latency_s", 0.0))) for r in rows)
    return {
        "acc_pct": round(acc, 2),
        "mean_prompt_chars": round(pchars, 1),
        "calls_per_task": round(calls, 2),
        "cost_usd": round(cost, 4),
        "p50_s": round(walls[int(0.50 * (len(walls) - 1))], 2),
        "p95_s": round(walls[int(0.95 * (len(walls) - 1))], 2),
    }


def emit_ces_runs_and_workspace(api_key: str, study_summary: dict[str, Any], scope_id: str) -> dict[str, Any]:
    os.environ["WANDB_API_KEY"] = api_key
    os.environ["WANDB_DISABLE_WEAVE"] = "true"
    os.environ["WANDB_EVALUATIONS_BACKEND_URL"] = CES_BASE_URL
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from workspace_write import mutate_view_with_retry, read_back_spec

    score_seeds = study_summary["arms"]["scorecard_only"]["seeds"]
    ces_seeds = study_summary["arms"]["ces_agent_lens"]["seeds"]

    arm_specs: list[dict[str, Any]] = [
        {
            "run_id": "mhk3-01-direct-0shot",
            "display_name": "1 · Zero-shot direct (no_memory)",
            "data_key": "no_memory",
            "family": "Context baseline",
            "is_voting": False,
            "color": "#94a3b8",
        },
        {
            "run_id": "mhk3-02-fewshot-5",
            "display_name": "2 · Shuffled 5-shot (fewshot_5)",
            "data_key": "fewshot_5",
            "family": "Context baseline",
            "is_voting": False,
            "color": "#64748b",
        },
        {
            "run_id": "mhk3-03-fewshot-30k",
            "display_name": "3 · 30k-char shuffle (fewshot_all)",
            "data_key": "fewshot_all",
            "family": "Context baseline",
            "is_voting": False,
            "color": "#2563eb",
        },
    ]
    score_colors = ["#f59e0b", "#d97706", "#b45309"]
    for idx, srow in enumerate(score_seeds):
        s = srow["seed"]
        arm_specs.append(
            {
                "run_id": f"mhk3-04-scorecard-s{s}",
                "display_name": f"4.{s} · Scorecard-only seed {s} ({srow['winner']})",
                "data_key": srow["winner"],
                "family": "Scorecard-only search",
                "is_voting": False,
                "color": score_colors[idx],
            }
        )
    ces_colors = ["#14b8a6", "#0d9488", "#0f766e"]
    for idx, crow in enumerate(ces_seeds):
        s = crow["seed"]
        arm_specs.append(
            {
                "run_id": f"mhk3-05-ces-lens-s{s}",
                "display_name": f"5.{s} · EvalTables + Agent Lens seed {s} ({crow['winner']})",
                "data_key": crow["winner"],
                "family": "EvalTables + Agent Lens search",
                "is_voting": False,
                "color": ces_colors[idx],
            }
        )
    arm_specs.extend(
        [
            {
                "run_id": "mhk3-04b-rule-scorecard-k1",
                "display_name": "4b · Rule + Scorecard K=1 (stratified_contrastive)",
                "data_key": "stratified_contrastive",
                "family": "Rule-guided K=1 comparator",
                "is_voting": False,
                "color": "#92400e",
            },
            {
                "run_id": "mhk3-05b-rule-trace-k1",
                "display_name": "5b · Rule + EvalTables + Lens K=1 (coverage_fill_retrieval)",
                "data_key": "coverage_fill_retrieval",
                "family": "Rule-guided K=1 comparator",
                "is_voting": False,
                "color": "#047857",
            },
            {
                "run_id": "mhk3-06-adaptive-3then2",
                "display_name": "6 · Adaptive vote 3-then-2 (fewshot_stop3_else5)",
                "data_key": "fewshot_stop3_else5",
                "family": "Test-time voting",
                "is_voting": True,
                "color": "#7c3aed",
            },
            {
                "run_id": "mhk3-07-parallel-vote5",
                "display_name": "7 · Parallel 5-vote (fewshot_parallel5)",
                "data_key": "fewshot_parallel5",
                "family": "Test-time voting",
                "is_voting": True,
                "color": "#4f46e5",
            },
        ]
    )

    settings = wandb.Settings(
        api_key=api_key,
        base_url=WANDB_BASE_URL,
        _disable_stats=True,
        _disable_meta=True,
        disable_git=True,
        save_code=False,
        console="off",
    )
    api = wandb.Api(overrides={"base_url": WANDB_BASE_URL}, api_key=api_key, timeout=60)

    finer_cols = [
        "task_id",
        "sec_filing_excerpt",
        "ground_truth_xbrl_tag",
        "predicted_xbrl_tag",
        "prompt_chars",
        "calls_used",
        "latency_s",
        "exact_match",
    ]
    b77_cols = [
        "task_id",
        "customer_query",
        "ground_truth_intent",
        "predicted_intent",
        "prompt_chars",
        "calls_used",
        "latency_s",
        "exact_match",
    ]
    mce_cols = [
        "case_id",
        "dataset",
        "target_hash",
        "prediction_hash",
        "prompt_chars",
        "calls_used",
        "latency_s",
        "exact_match",
    ]

    logged_runs: list[dict[str, Any]] = []
    skip_runs = "--workspace-and-traces-only" in sys.argv
    with tempfile.TemporaryDirectory() as tmpdir:
        for spec in arm_specs:
            if skip_runs:
                logged_runs.append(
                    {
                        "run_id": spec["run_id"],
                        "display_name": spec["display_name"],
                        "url": f"https://forge.coreweave.com/wandb/{ENTITY}/{PUBLIC_PROJECT}/runs/{spec['run_id']}",
                    }
                )
                continue
            dk = spec["data_key"]
            is_v = spec["is_voting"]
            m_sum = _summarize_mce_from_files(dk, is_voting=is_v)
            f_rows = _load_finer_rows(dk, is_voting=is_v)
            f_sum = _summarize_single(f_rows)
            b_rows = None if is_v else _load_b77_rows(dk)
            b_sum = _summarize_single(b_rows) if b_rows is not None else None
            m_rows = _load_mce_rows(dk, is_voting=is_v)

            metrics: dict[str, Any] = {
                "mce_accuracy_pct": m_sum["macro_pct"],
                "mce_uspto_pct": m_sum["per_ds"]["USPTO"],
                "mce_symptom_pct": m_sum["per_ds"]["Symptom2Disease"],
                "mce_lawbench_pct": m_sum["per_ds"]["LawBench"],
                "finer_accuracy_pct": f_sum["acc_pct"],
                "mce_calls_per_task": m_sum["calls_per_task"],
                "finer_calls_per_task": f_sum["calls_per_task"],
                "mce_pass_cost_usd": m_sum["cost_usd"],
                "finer_pass_cost_usd": f_sum["cost_usd"],
                "mce_mean_prompt_chars": m_sum["mean_prompt_chars"],
                "finer_mean_prompt_chars": f_sum["mean_prompt_chars"],
                "mce_p50_latency_s": m_sum["p50_s"],
                "mce_p95_latency_s": m_sum["p95_s"],
                "finer_p50_latency_s": f_sum["p50_s"],
                "finer_p95_latency_s": f_sum["p95_s"],
            }
            if b_sum is not None:
                metrics["banking77_accuracy_pct"] = b_sum["acc_pct"]
                metrics["banking77_mean_prompt_chars"] = b_sum["mean_prompt_chars"]
                metrics["banking77_pass_cost_usd"] = b_sum["cost_usd"]
            if is_v:
                metrics["adaptive_p50_latency_s"] = m_sum["p50_s"]
                metrics["adaptive_p95_latency_s"] = m_sum["p95_s"]

            cfg = {
                "snapshot_id": SNAPSHOT_ID,
                "arm": spec["display_name"],
                "family": spec["family"],
                "candidate_module": dk,
                "solver_model": "openai/gpt-oss-120b",
                "proposer_model": "zai-org/GLM-5.3" if "seed" in spec["display_name"] else "none",
                "eval_table_backend": "ces",
            }

            finer_et_data = [
                [
                    f"finer_{int(r['index']):03d}",
                    (r.get("raw_question") or "")[:380],
                    str(r.get("target") or r.get("target_answer") or ""),
                    str(r.get("predicted_answer") or ""),
                    int(r.get("prompt_chars") or 0),
                    int(r.get("calls", r.get("calls_used", 1))),
                    round(float(r.get("wall_s", r.get("latency_s", 0.0))), 2),
                    bool(r["correct"]),
                ]
                for r in f_rows
            ]
            mce_et_data = [
                [
                    f"{r['dataset']}_{int(r['index']):03d}",
                    str(r["dataset"]),
                    str(r.get("_target_norm_sha") or sha12(str(r.get("target") or r.get("target_answer") or ""))),
                    str(r.get("_pred_norm_sha") or sha12(str(r.get("predicted_answer") or ""))),
                    int(r.get("prompt_chars") or 0),
                    int(r.get("calls", r.get("calls_used", 1))),
                    round(float(r.get("wall_s", r.get("latency_s", 0.0))), 2),
                    bool(r["correct"]),
                ]
                for r in m_rows
            ]

            with wandb.init(
                entity=ENTITY,
                project=PUBLIC_PROJECT,
                id=spec["run_id"],
                name=spec["display_name"],
                group=SNAPSHOT_ID,
                job_type="ces-clean-k3-eval",
                config=cfg,
                dir=tmpdir,
                resume="allow",
                settings=settings,
            ) as run:
                finer_et = wandb.EvalTable(
                    columns=finer_cols,
                    data=finer_et_data,
                    input_columns=["task_id", "sec_filing_excerpt", "ground_truth_xbrl_tag"],
                    output_columns=["predicted_xbrl_tag", "prompt_chars", "calls_used", "latency_s"],
                    score_columns=["exact_match"],
                    backend="ces",
                    unsupported_media_mode="raise",
                )
                mce_et = wandb.EvalTable(
                    columns=mce_cols,
                    data=mce_et_data,
                    input_columns=["case_id", "dataset", "target_hash"],
                    output_columns=["prediction_hash", "prompt_chars", "calls_used", "latency_s"],
                    score_columns=["exact_match"],
                    backend="ces",
                    unsupported_media_mode="raise",
                )
                log_payload: dict[str, Any] = {**metrics, "finer_xbrl_eval": finer_et, "mce_benchmark_eval": mce_et}
                b_ver = None
                if b_rows is not None:
                    b77_et_data = [
                        [
                            f"b77_{int(r['index']):03d}",
                            (r.get("raw_question") or "")[:380],
                            str(r.get("target") or ""),
                            str(r.get("predicted_answer") or ""),
                            int(r.get("prompt_chars") or 0),
                            int(r.get("calls", 1)),
                            round(float(r.get("wall_s", 0.0)), 2),
                            bool(r["correct"]),
                        ]
                        for r in b_rows
                    ]
                    b77_et = wandb.EvalTable(
                        columns=b77_cols,
                        data=b77_et_data,
                        input_columns=["task_id", "customer_query", "ground_truth_intent"],
                        output_columns=["predicted_intent", "prompt_chars", "calls_used", "latency_s"],
                        score_columns=["exact_match"],
                        backend="ces",
                        unsupported_media_mode="raise",
                    )
                    log_payload["banking77_intent_eval"] = b77_et
                run.log(log_payload)
                f_ver = finer_et._immutable_write_result.history_value["evaluation_version_id"]
                m_ver = mce_et._immutable_write_result.history_value["evaluation_version_id"]
                if b_rows is not None:
                    b_ver = b77_et._immutable_write_result.history_value["evaluation_version_id"]
                r_url = forge_url(run.url)

            api.run(f"{ENTITY}/{PUBLIC_PROJECT}/{spec['run_id']}").summary.update(metrics)
            verify_ces_version(api_key, scope_id, f_ver, 100)
            verify_ces_version(api_key, scope_id, m_ver, 412)
            if b_ver is not None:
                verify_ces_version(api_key, scope_id, b_ver, 200)
            print(
                f"  [CES public] {spec['run_id']} verified -> mce={m_ver} (412), finer={f_ver} (100), b77={b_ver}",
                flush=True,
            )
            logged_runs.append(
                {
                    "run_id": spec["run_id"],
                    "display_name": spec["display_name"],
                    "url": r_url,
                    "mce_ces_version_id": m_ver,
                    "finer_ces_version_id": f_ver,
                    "b77_ces_version_id": b_ver,
                }
            )

    workspace = ws.Workspace(
        name="Meta-Harness: Multi-Seed CES EvalTables & Agent Lens",
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        sections=[
            ws.Section(
                name="Accuracy, Transfer & Latency Summary",
                is_open=True,
                panels=[
                    wr.BarPlot(
                        title="412-task MCE macro accuracy (%)",
                        metrics=["mce_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=15,
                    ),
                    wr.BarPlot(
                        title="Unseen FiNER 100-task SEC XBRL accuracy (%)",
                        metrics=["finer_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=15,
                    ),
                    wr.BarPlot(
                        title="Blind Banking77 200-task transfer accuracy (%)",
                        metrics=["banking77_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=15,
                    ),
                    wr.BarPlot(
                        title="Voting latency trade-off: p50 vs p95 (seconds)",
                        metrics=["adaptive_p50_latency_s", "adaptive_p95_latency_s"],
                        orientation="h",
                        max_bars_to_show=15,
                    ),
                ],
            )
        ],
    )
    saved_ws = workspace.save()
    ws_wandb_url = saved_ws.url

    ref_node = run_gql_node_id("mhk3-03-fewshot-30k")
    compared_nodes = [
        {"runId": run_gql_node_id("mhk3-05-ces-lens-s3")},
        {"runId": run_gql_node_id("mhk3-05-ces-lens-s1")},
        {"runId": run_gql_node_id("mhk3-04-scorecard-s1")},
        {"runId": run_gql_node_id("mhk3-05b-rule-trace-k1")},
    ]
    color_map = {s["run_id"]: s["color"] for s in arm_specs}

    def _rand_id() -> str:
        return "".join(random.choices(string.ascii_lowercase + string.digits, k=9))

    def _mutate(spec_dict: dict[str, Any]) -> None:
        sec = spec_dict.setdefault("section", {})
        sec.setdefault("workspaceSettings", {})["shouldAutoGeneratePanels"] = False
        rs = sec["runSets"][0]
        rs["filters"] = {
            "op": "OR",
            "filters": [
                {
                    "op": "AND",
                    "filters": [
                        {
                            "key": {"section": "config", "name": "snapshot_id"},
                            "op": "=",
                            "value": SNAPSHOT_ID,
                            "disabled": False,
                        }
                    ],
                }
            ],
        }
        custom_colors = sec.setdefault("customRunColors", {})
        for rid, col in color_map.items():
            custom_colors[rid] = col
            custom_colors[run_gql_node_id(rid)] = col

        pbank = sec.setdefault("panelBankConfig", {})
        sections_list = pbank.setdefault("sections", [])
        sections_list[:] = [s for s in sections_list if s.get("name") != "Eval Tables"]

        eval_section = {
            "__id__": _rand_id(),
            "name": "Eval Tables",
            "isOpen": True,
            "pinned": False,
            "sorted": 0,
            "type": "flow",
            "flowConfig": {
                "snapToColumns": True,
                "columnsPerPage": 1,
                "rowsPerPage": 3,
                "gutterWidth": 16,
                "boxWidth": 1200,
                "boxHeight": 720,
            },
            "panels": [
                {
                    "__id__": _rand_id(),
                    "viewType": "Evaluation Tables",
                    "isAuto": False,
                    "config": {
                        "evalName": "finer_xbrl_eval",
                        "evalTableType": "eval-table-ces",
                        "referenceRunId": ref_node,
                        "comparedEvals": compared_nodes,
                        "syncStep": False,
                    },
                },
                {
                    "__id__": _rand_id(),
                    "viewType": "Evaluation Tables",
                    "isAuto": False,
                    "config": {
                        "evalName": "banking77_intent_eval",
                        "evalTableType": "eval-table-ces",
                        "referenceRunId": ref_node,
                        "comparedEvals": compared_nodes,
                        "syncStep": False,
                    },
                },
                {
                    "__id__": _rand_id(),
                    "viewType": "Evaluation Tables",
                    "isAuto": False,
                    "config": {
                        "evalName": "mce_benchmark_eval",
                        "evalTableType": "eval-table-ces",
                        "referenceRunId": ref_node,
                        "comparedEvals": compared_nodes,
                        "syncStep": False,
                    },
                },
            ],
        }
        sections_list.insert(0, eval_section)

    ws_api = wandb.Api(timeout=60)
    res_mut, _ = mutate_view_with_retry(
        ws_api,
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        view_url=ws_wandb_url,
        view_token=None,
        display_contains=None,
        mutate=_mutate,
    )
    verify_spec = read_back_spec(ws_api, ENTITY, PUBLIC_PROJECT, res_mut["view"]["name"])
    sec_names = [s.get("name") for s in verify_spec["section"]["panelBankConfig"]["sections"]]
    print("  [Workspace] Verified saved view sections:", sec_names, "->", forge_url(ws_wandb_url), flush=True)

    return {
        "workspace_url": forge_url(ws_wandb_url),
        "workspace_wandb_url": ws_wandb_url,
        "runs": logged_runs,
    }


def emit_agent_lens_traces(api_key: str) -> dict[str, Any]:
    for name in [n for n in os.environ if n.startswith("OTEL_")]:
        os.environ.pop(name, None)
    os.environ["OTEL_BSP_MAX_EXPORT_BATCH_SIZE"] = "32"
    os.environ["OTEL_EXPORTER_OTLP_TRACES_COMPRESSION"] = "gzip"
    os.environ["NETRC"] = os.devnull

    from coreweave.forge.agentlens import tracing
    from opentelemetry import trace as otel_trace

    class CandidateValidationGateError(Exception):
        pass

    CandidateValidationGateError.__module__ = "builtins"

    client = tracing.init(
        f"{ENTITY}/{PUBLIC_PROJECT}",
        api_key=api_key,
        base_url=TRACE_BASE_URL,
        service_name="meta-harness-clean-k3-agent-lens",
        autopatch_integrations=False,
    )

    emitted: list[dict[str, Any]] = []
    try:
        for arm, short_tag, label_prefix in [
            ("ces_agent_lens", "ces-lens", "Unconfounded CES EvalTables + Agent Lens Proposer"),
            ("scorecard_only", "scorecard", "Unconfounded Scorecard-Only Proposer"),
        ]:
            for seed in (1, 2, 3):
                for r_idx in (1, 2):
                    pfile = STATE_DIR / "trajectories" / f"{arm}_seed{seed}" / f"proposer_round_{r_idx}.json"
                    if not pfile.exists():
                        continue
                    sess = json.loads(pfile.read_text(encoding="utf-8"))
                    conv_id = f"mh-clean-{short_tag}-s{seed}-r{r_idx}"
                    conv_name = f"{label_prefix} · Seed {seed} · Round {r_idx} (GLM-5.3)"
                    sub_names = [c["name"] for c in sess["submitted"]]
                    spans = sess["span_events"]
                    t_start = parse_iso_utc(spans[0]["attempt_record"].get("started_utc")) if spans else dt.datetime.now(dt.timezone.utc)
                    t_end = parse_iso_utc(spans[-1]["attempt_record"].get("ended_utc"), t_start + dt.timedelta(seconds=30)) if spans else t_start + dt.timedelta(seconds=30)
                    if t_end <= t_start:
                        t_end = t_start + dt.timedelta(seconds=5)

                    with tracing.Conversation(
                        conversation_id=conv_id,
                        conversation_name=conv_name,
                        attributes={
                            "study": SNAPSHOT_ID,
                            "proposer_arm": arm,
                            "seed": seed,
                            "round": r_idx,
                            "submitted_candidates": ",".join(sub_names),
                        },
                    ):
                        turn = tracing.Turn(
                            agent_name="meta-harness-clean-proposer",
                            agent_version=f"{short_tag}-s{seed}-r{r_idx}",
                            messages=[
                                tracing.Message(
                                    role="user",
                                    parts=[tracing.TextPart(content=f"Trajectory seed={seed} | Round {r_idx} of 2 (identical zero-hint prompt)")],
                                ),
                                tracing.Message(
                                    role="assistant",
                                    parts=[tracing.TextPart(content=f"Submitted 3 validated MemorySystem modules: {', '.join(sub_names)}")],
                                ),
                            ],
                            started_at=t_start,
                            ended_at=t_end,
                        )
                        with turn:
                            trace_id = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
                            turn.set_attributes(
                                {
                                    "proposer.arm": arm,
                                    "proposer.seed": seed,
                                    "proposer.round": r_idx,
                                    "proposer.model": "zai-org/GLM-5.3",
                                    "proposer.zero_hint_prompt": True,
                                }
                            )
                            for ev in spans:
                                att = ev["attempt_record"]
                                s0 = parse_iso_utc(att.get("started_utc"), t_start)
                                s1 = parse_iso_utc(att.get("ended_utc"), s0 + dt.timedelta(seconds=1))
                                if s1 <= s0:
                                    s1 = s0 + dt.timedelta(milliseconds=500)
                                out_parts = []
                                if ev.get("reasoning_content"):
                                    out_parts.append(tracing.ReasoningPart(content=str(ev["reasoning_content"])[:2500]))
                                tc_names = [tc.get("function", {}).get("name", "") for tc in (ev.get("tool_calls") or [])]
                                out_txt = ev.get("assistant_content") or (f"Tool calls: {', '.join(tc_names)}")
                                out_parts.append(tracing.TextPart(content=out_txt[:2500]))
                                llm_span = tracing.LLM(
                                    model="zai-org/GLM-5.3",
                                    provider_name="coreweave-forge",
                                    response_model=att.get("response_model") or "zai-org/GLM-5.3",
                                    response_id=att.get("response_id") or "",
                                    input_messages=[
                                        tracing.Message(
                                            role="user",
                                            parts=[tracing.TextPart(content=f"{label_prefix} seed {seed} round {r_idx} turn {ev['turn']}")],
                                        )
                                    ],
                                    system_instructions=["Identical zero-hint Meta-Harness proposer prompt"],
                                    output_messages=[tracing.Message(role="assistant", parts=out_parts)],
                                    request_max_tokens=16384,
                                    request_temperature=0.7,
                                    finish_reasons=[att.get("finish_reason") or "stop"],
                                    started_at=s0,
                                    ended_at=s1,
                                )
                                llm_span.usage = tracing.Usage(
                                    input_tokens=att.get("prompt_tokens") or 0,
                                    output_tokens=att.get("completion_tokens") or 0,
                                    total_tokens=(att.get("prompt_tokens") or 0) + (att.get("completion_tokens") or 0),
                                    reasoning_tokens=att.get("reasoning_tokens") or 0,
                                )
                                with llm_span:
                                    llm_span.set_attributes({"turn": ev["turn"], "cost_usd": att.get("cost_usd") or 0.0})

                                cursor_t = s1
                                for tr_idx, tr in enumerate(ev.get("tool_results") or []):
                                    dur = max(0.015, float(tr.get("duration_s") or 0.02))
                                    t_end_sp = cursor_t + dt.timedelta(seconds=dur)
                                    tc_obj = (ev.get("tool_calls") or [])[tr_idx] if tr_idx < len(ev.get("tool_calls") or []) else {}
                                    raw_args = str(tc_obj.get("function", {}).get("arguments") or "{}")[:600]
                                    t_span = tracing.Tool(
                                        name=tr["tool_name"],
                                        tool_call_id=tc_obj.get("id") or f"tc_{ev['turn']}_{tr_idx}",
                                        arguments=raw_args,
                                        result=tr["result_preview"],
                                        started_at=cursor_t,
                                        ended_at=t_end_sp,
                                    )
                                    with t_span:
                                        t_span.set_attributes({"arm": arm, "seed": seed, "round": r_idx})
                                        if '"valid": false' in tr["result_preview"].lower() or '"error":' in tr["result_preview"].lower():
                                            t_span.record_error(CandidateValidationGateError(tr["result_preview"][:220]))
                                    cursor_t = t_end_sp
                    client.force_flush()
                    emitted.append(
                        {
                            "role": f"proposer_{short_tag}_s{seed}_r{r_idx}",
                            "conversation_id": conv_id,
                            "trace_id": trace_id,
                            "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                        }
                    )
                    print(f"  [Agent Lens] emitted {conv_id}", flush=True)
    finally:
        client.shutdown()
    return {"conversations": emitted}


def main() -> int:
    api_key = load_api_key()
    study_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    proj_info = ensure_public_project(api_key)
    scope_id = proj_info["internalId"]
    print(f"Verified USER_READ on {ENTITY}/{PUBLIC_PROJECT} (scope_id={scope_id})", flush=True)

    ws_export = emit_ces_runs_and_workspace(api_key, study_summary, scope_id)
    al_export = emit_agent_lens_traces(api_key)

    manifest = {
        "exported_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "entity": ENTITY,
        "project": PUBLIC_PROJECT,
        "scope_id": scope_id,
        "snapshot_id": SNAPSHOT_ID,
        **ws_export,
        **al_export,
    }
    out_file = RESULTS_DIR / "public_clean_ab_export.json"
    out_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Export complete -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
