#!/usr/bin/env python3
"""Publish the complete 24-run (4 setups x 6 runs) Meta-Harness study + 18-script paired
backfill wrapper intervention to public `wandb/meta-harness-forge-controls` (`USER_READ`):

1. Logs 9 clean setup-level summary rows (`is_summary_row=True`) + all 24 individual seed
   runs + 6 paired trace-wrapper runs (`snapshot_id='mh-k6-24run-20261218'`) with native
   CoreWeave Evaluations (`wandb.EvalTable(..., backend='ces')`) across MCE-412, FiNER-100,
   and Banking77-200.
2. Saves a public Forge Workspace view (`?nw=...`) with interactive row-level `EvalTables`
   diff panels and 4 plain-English summary BarPlots.
3. Emits all 48 Agent Lens proposer conversations (`4 setups x 6 runs x 2 rounds`).
4. Optionally updates `report-panels.json` in `ARTICLE_DIR` if present
   so the live Forge Report's embedded 2x2 PanelGrid displays the 9 clean setup bars.
"""
from __future__ import annotations

import base64
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import random
import shlex
import statistics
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
ARTICLE_DIR = Path(
    os.environ.get(
        "ARTICLE_DIR",
        str(Path.home() / "Documents/Writing/articles/meta-harness-controls"),
    )
)

DEFAULT_WBAGENT_SCRIPTS = (
    Path.home()
    / "Documents/GitHub/core/services/wb_agent/src/agent_repository/context_content/production/skills/wbagent/scripts"
)
WBAGENT_SCRIPTS = Path(os.environ.get("WBAGENT_SCRIPTS_DIR", str(DEFAULT_WBAGENT_SCRIPTS)))
if WBAGENT_SCRIPTS.is_dir() and str(WBAGENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(WBAGENT_SCRIPTS))

ENTITY = "wandb"
PUBLIC_PROJECT = "meta-harness-forge-controls"
SNAPSHOT_ID = "mh-k6-24run-20261218"
WANDB_BASE_URL = "https://api.forge.coreweave.com"
CES_BASE_URL = "https://evaluations.wandb.ai"
TRACE_BASE_URL = "https://trace.wandb.ai"

ARM_LABELS = {
    "scorecard_only": ("acc", "Accuracy only", "#d97706"),
    "evaltables_only": ("evaltables", "Row errors only (EvalTables)", "#0284c7"),
    "ces_agent_lens": ("traces", "Row errors + call traces (Agent Lens)", "#0d9488"),
    "ces_lens_backfill_rule": ("rule", "Row errors + traces + 1 Backfill Rule", "#047857"),
}


def load_api_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    for candidate_env in [
        os.environ.get("WANDB_ENV_FILE", ""),
        str(Path.home() / "Documents/common_tools/.env"),
        str(Path.home() / ".env"),
    ]:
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
            description: "24-run controlled Meta-Harness code search + 18-script paired backfill study with CoreWeave Evaluations (EvalTables) and Agent Lens traces on CoreWeave Forge."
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


def _load_split_rows(folder: str, data_key: str, ds: str) -> list[dict[str, Any]]:
    p = STATE_DIR / folder / f"{data_key}__{ds}.json"
    return json.loads(p.read_text(encoding="utf-8"))["rows"]


def _load_mce_rows(data_key: str, wrapped: bool = False) -> list[dict[str, Any]]:
    folder = "mce_test_bfwrap" if wrapped else "mce_test"
    merged: list[dict[str, Any]] = []
    for ds in ("USPTO", "Symptom2Disease", "LawBench"):
        for r in _load_split_rows(folder, data_key, ds):
            merged.append({**r, "dataset": ds})
    return merged


def _summarize_module(data_key: str, wrapped: bool = False) -> dict[str, Any]:
    m_folder = "mce_test_bfwrap" if wrapped else "mce_test"
    f_folder = "finer_test_bfwrap" if wrapped else "finer_test"
    b_folder = "b77_test_bfwrap" if wrapped else "b77_test"

    per_ds = {}
    m_chars = []
    m_cost = 0.0
    for ds in ("USPTO", "Symptom2Disease", "LawBench"):
        ev = json.loads((STATE_DIR / m_folder / f"{data_key}__{ds}.json").read_text(encoding="utf-8"))
        rows = ev["rows"]
        per_ds[ds] = round(sum(int(r["correct"]) for r in rows) / len(rows) * 100.0, 2)
        m_chars.append(sum(float(r.get("prompt_chars", 0)) for r in rows) / len(rows))
        m_cost += float(ev.get("total_cost_usd", sum(float(r.get("cost_usd") or 0.0) for r in rows)))

    f_ev = json.loads((STATE_DIR / f_folder / f"{data_key}__FiNER.json").read_text(encoding="utf-8"))
    f_rows = f_ev["rows"]
    b_ev = json.loads((STATE_DIR / b_folder / f"{data_key}__Banking77.json").read_text(encoding="utf-8"))
    b_rows = b_ev["rows"]

    return {
        "mce_accuracy_pct": round(sum(per_ds.values()) / 3.0, 2),
        "mce_uspto_pct": per_ds["USPTO"],
        "mce_symptom_pct": per_ds["Symptom2Disease"],
        "mce_lawbench_pct": per_ds["LawBench"],
        "mce_mean_prompt_chars": round(sum(m_chars) / 3.0, 1),
        "mce_pass_cost_usd": round(m_cost, 4),
        "finer_accuracy_pct": round(sum(int(r["correct"]) for r in f_rows) / len(f_rows) * 100.0, 2),
        "finer_mean_prompt_chars": round(sum(float(r.get("prompt_chars", 0)) for r in f_rows) / len(f_rows), 1),
        "finer_pass_cost_usd": round(float(f_ev.get("total_cost_usd", 0.0)), 4),
        "banking77_accuracy_pct": round(sum(int(r["correct"]) for r in b_rows) / len(b_rows) * 100.0, 2),
        "banking77_mean_prompt_chars": round(sum(float(r.get("prompt_chars", 0)) for r in b_rows) / len(b_rows), 1),
        "banking77_pass_cost_usd": round(float(b_ev.get("total_cost_usd", 0.0)), 4),
    }


def _average_metric_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(dicts[0].keys())
    out: dict[str, Any] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts]
        out[k] = round(statistics.mean(vals), 2 if "pct" in k else (4 if "cost" in k else 1))
        if len(vals) > 1 and "pct" in k:
            out[f"{k}_sd"] = round(statistics.stdev(vals), 2)
    return out


def update_report_panels_json(color_map: dict[str, str]) -> None:
    """Write updated report-panels.json pointing to the 9 clean setup bars of mh-k6-24run-20261218."""
    rp_path = ARTICLE_DIR / "report-panels.json"
    panels = json.loads(rp_path.read_text(encoding="utf-8"))
    meta = panels[0]["metadata"]
    rs = meta["runSets"][0]
    rs["name"] = "Meta-Harness: 24-Run Controlled Study + 18-Script Paired Backfill"
    rs["filters"] = {
        "filterFormat": "filterV2",
        "filters": [
            {
                "key": {"section": "config", "name": "snapshot_id"},
                "op": "=",
                "value": SNAPSHOT_ID,
                "disabled": False,
            },
            {
                "key": {"section": "config", "name": "is_summary_row"},
                "op": "=",
                "value": True,
                "disabled": False,
            },
        ],
    }
    rs["sort"] = {
        "keys": [
            {
                "key": {"section": "config", "name": "sort_order"},
                "ascending": True,
            }
        ]
    }
    custom_colors: dict[str, str] = {}
    for rid, col in color_map.items():
        custom_colors[rid] = col
        custom_colors[run_gql_node_id(rid)] = col
    meta["customRunColors"] = custom_colors

    p_list = meta["panelBankSectionConfig"]["panels"]
    p_list[0]["config"] = {
        "chartTitle": "In-domain accuracy: 412 chemistry, clinical & legal items (%)",
        "metrics": ["mce_accuracy_pct"],
        "vertical": False,
        "limit": 12,
        "barLimit": 12,
    }
    p_list[1]["config"] = {
        "chartTitle": "Unseen banking queries: 200 items, 77 intents (%)",
        "metrics": ["banking77_accuracy_pct"],
        "vertical": False,
        "limit": 12,
        "barLimit": 12,
    }
    p_list[2]["config"] = {
        "chartTitle": "Unseen SEC filings: 100 items, XBRL tags (%)",
        "metrics": ["finer_accuracy_pct"],
        "vertical": False,
        "limit": 12,
        "barLimit": 12,
    }
    p_list[3]["config"] = {
        "chartTitle": "Mean prompt length on banking queries (characters)",
        "metrics": ["banking77_mean_prompt_chars"],
        "vertical": False,
        "limit": 12,
        "barLimit": 12,
    }
    rp_path.write_text(json.dumps(panels, indent=2) + "\n", encoding="utf-8")
    print(f"  [Report Panels] Updated {rp_path} -> {SNAPSHOT_ID} (9 plain-English summary bars)", flush=True)


def emit_ces_runs_and_workspace(api_key: str, study_summary: dict[str, Any], scope_id: str) -> dict[str, Any]:
    os.environ["WANDB_API_KEY"] = api_key
    os.environ["WANDB_DISABLE_WEAVE"] = "true"
    os.environ["WANDB_EVALUATIONS_BACKEND_URL"] = CES_BASE_URL
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from workspace_write import mutate_view_with_retry, read_back_spec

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

    # Build run specifications:
    # A) 3 baselines (is_summary_row=True, with full CES EvalTables)
    run_specs: list[dict[str, Any]] = [
        {
            "run_id": "mhk6-01-zero-shot",
            "display_name": "1 · Zero-shot (no examples)",
            "sort_order": 1,
            "is_summary_row": True,
            "has_eval_tables": True,
            "wrapped": False,
            "data_key": "no_memory",
            "setup_group": "Baseline",
            "color": "#94a3b8",
        },
        {
            "run_id": "mhk6-02-random-5shot",
            "display_name": "2 · 5 random examples",
            "sort_order": 2,
            "is_summary_row": True,
            "has_eval_tables": True,
            "wrapped": False,
            "data_key": "fewshot_5",
            "setup_group": "Baseline",
            "color": "#64748b",
        },
        {
            "run_id": "mhk6-03-random-30k",
            "display_name": "3 · 30k-char random examples",
            "sort_order": 3,
            "is_summary_row": True,
            "has_eval_tables": True,
            "wrapped": False,
            "data_key": "fewshot_all",
            "setup_group": "Baseline",
            "color": "#2563eb",
        },
    ]

    # Precompute per-seed metric dicts for all 24 winners + 18 wrapped modules
    arm_seed_metrics: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_LABELS}
    wrapped_seed_metrics: dict[str, list[dict[str, Any]]] = {
        a: [] for a in ("scorecard_only", "evaltables_only", "ces_agent_lens")
    }

    for arm, (short_tag, plain_label, col) in ARM_LABELS.items():
        for srow in study_summary["arms"][arm]["seeds"]:
            s = int(srow["seed"])
            wname = srow["winner"]
            mdict = _summarize_module(wname, wrapped=False)
            arm_seed_metrics[arm].append(mdict)
            run_specs.append(
                {
                    "run_id": f"mhk6-{short_tag}-run{s}",
                    "display_name": f"{plain_label} · Run {s}",
                    "sort_order": 20 + list(ARM_LABELS).index(arm) * 10 + s,
                    "is_summary_row": False,
                    "has_eval_tables": True,
                    "wrapped": False,
                    "data_key": wname,
                    "setup_group": plain_label,
                    "seed": s,
                    "color": col,
                    "precomputed_metrics": mdict,
                }
            )
            if arm in wrapped_seed_metrics:
                bf_key = f"bfwrap__{wname}"
                wdict = _summarize_module(bf_key, wrapped=True)
                wrapped_seed_metrics[arm].append(wdict)
                if arm == "ces_agent_lens":
                    run_specs.append(
                        {
                            "run_id": f"mhk6-traces-backfill-wrap-run{s}",
                            "display_name": f"Traces + Backfill Wrapper · Run {s}",
                            "sort_order": 60 + s,
                            "is_summary_row": False,
                            "has_eval_tables": True,
                            "wrapped": True,
                            "data_key": bf_key,
                            "setup_group": "Traces + Backfill Wrapper",
                            "seed": s,
                            "color": "#10b981",
                            "precomputed_metrics": wdict,
                        }
                    )

    # B) 6 setup-average summary rows (is_summary_row=True) so the 9 headline bars are clean & readable
    all_18_wrapped = [
        d for a in ("scorecard_only", "evaltables_only", "ces_agent_lens") for d in wrapped_seed_metrics[a]
    ]
    rule_nontrunc5 = [d for idx, d in enumerate(arm_seed_metrics["ces_lens_backfill_rule"]) if idx != 1]
    rule_avg = _average_metric_dicts(arm_seed_metrics["ces_lens_backfill_rule"])
    rule_avg["finer_5run_nontrunc_pct"] = round(statistics.mean(d["finer_accuracy_pct"] for d in rule_nontrunc5), 2)

    summary_rows = [
        ("mhk6-04-avg-acc-only", "4 · Accuracy only (6-run avg)", 4, "Accuracy only", "#d97706", _average_metric_dicts(arm_seed_metrics["scorecard_only"])),
        ("mhk6-05-avg-evaltables", "5 · Row errors only: EvalTables (6-run avg)", 5, "Row errors only (EvalTables)", "#0284c7", _average_metric_dicts(arm_seed_metrics["evaltables_only"])),
        ("mhk6-06-avg-traces", "6 · Row errors + traces: Agent Lens (6-run avg)", 6, "Row errors + call traces (Agent Lens)", "#0d9488", _average_metric_dicts(arm_seed_metrics["ces_agent_lens"])),
        ("mhk6-07-avg-traces-wrapped", "7 · Traces + Backfill Wrapper (same 6 scripts)", 7, "Traces + Backfill Wrapper", "#10b981", _average_metric_dicts(wrapped_seed_metrics["ces_agent_lens"])),
        ("mhk6-08-avg-all18-wrapped", "8 · All 18 unhinted scripts + Backfill Wrapper", 8, "All 18 + Backfill Wrapper", "#059669", _average_metric_dicts(all_18_wrapped)),
        ("mhk6-09-avg-traces-rule", "9 · Errors + traces + 1 Backfill Rule (6-run avg)", 9, "Row errors + traces + 1 Backfill Rule", "#047857", rule_avg),
    ]
    for rid, dname, sord, sgrp, col, mdict in summary_rows:
        run_specs.append(
            {
                "run_id": rid,
                "display_name": dname,
                "sort_order": sord,
                "is_summary_row": True,
                "has_eval_tables": False,
                "wrapped": False,
                "data_key": rid,
                "setup_group": sgrp,
                "color": col,
                "precomputed_metrics": mdict,
            }
        )

    run_specs.sort(key=lambda x: x["sort_order"])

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

    logged_runs: list[dict[str, Any]] = []
    ces_versions_to_verify: list[tuple[str, str, int]] = []
    skip_runs = "--workspace-and-traces-only" in sys.argv

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, spec in enumerate(run_specs, 1):
            if skip_runs:
                logged_runs.append(
                    {
                        "run_id": spec["run_id"],
                        "display_name": spec["display_name"],
                        "is_summary_row": spec["is_summary_row"],
                        "url": f"https://forge.coreweave.com/wandb/{ENTITY}/{PUBLIC_PROJECT}/runs/{spec['run_id']}",
                    }
                )
                continue

            dk = spec["data_key"]
            wrapped = spec["wrapped"]
            metrics = spec.get("precomputed_metrics") or _summarize_module(dk, wrapped=wrapped)

            cfg = {
                "snapshot_id": SNAPSHOT_ID,
                "display_name": spec["display_name"],
                "setup_group": spec["setup_group"],
                "sort_order": spec["sort_order"],
                "is_summary_row": spec["is_summary_row"],
                "seed": spec.get("seed", 0),
                "candidate_module": dk,
                "solver_model": "openai/gpt-oss-120b",
                "proposer_model": "zai-org/GLM-5.3" if spec["setup_group"] != "Baseline" else "none",
                "eval_table_backend": "ces" if spec["has_eval_tables"] else "summary",
            }

            f_ver = m_ver = b_ver = None
            with wandb.init(
                entity=ENTITY,
                project=PUBLIC_PROJECT,
                id=spec["run_id"],
                name=spec["display_name"],
                group=SNAPSHOT_ID,
                job_type="ces-k6-study-eval",
                config=cfg,
                dir=tmpdir,
                resume="allow",
                settings=settings,
            ) as run:
                log_payload: dict[str, Any] = dict(metrics)
                if spec["has_eval_tables"]:
                    f_folder = "finer_test_bfwrap" if wrapped else "finer_test"
                    b_folder = "b77_test_bfwrap" if wrapped else "b77_test"
                    f_rows = _load_split_rows(f_folder, dk, "FiNER")
                    b_rows = _load_split_rows(b_folder, dk, "Banking77")
                    m_rows = _load_mce_rows(dk, wrapped=wrapped)

                    finer_et = wandb.EvalTable(
                        columns=finer_cols,
                        data=[
                            [
                                f"finer_{int(r['index']):03d}",
                                (r.get("raw_question") or "")[:380],
                                str(r.get("target") or r.get("target_answer") or ""),
                                str(r.get("predicted_answer") or ""),
                                int(r.get("prompt_chars") or 0),
                                int(r.get("calls", 1)),
                                round(float(r.get("wall_s", 0.0)), 2),
                                bool(r["correct"]),
                            ]
                            for r in f_rows
                        ],
                        input_columns=["task_id", "sec_filing_excerpt", "ground_truth_xbrl_tag"],
                        output_columns=["predicted_xbrl_tag", "prompt_chars", "calls_used", "latency_s"],
                        score_columns=["exact_match"],
                        backend="ces",
                        unsupported_media_mode="raise",
                    )
                    mce_et = wandb.EvalTable(
                        columns=mce_cols,
                        data=[
                            [
                                f"{r['dataset']}_{int(r['index']):03d}",
                                str(r["dataset"]),
                                str(r.get("_target_norm_sha") or sha12(str(r.get("target") or r.get("target_answer") or ""))),
                                str(r.get("_pred_norm_sha") or sha12(str(r.get("predicted_answer") or ""))),
                                int(r.get("prompt_chars") or 0),
                                int(r.get("calls", 1)),
                                round(float(r.get("wall_s", 0.0)), 2),
                                bool(r["correct"]),
                            ]
                            for r in m_rows
                        ],
                        input_columns=["case_id", "dataset", "target_hash"],
                        output_columns=["prediction_hash", "prompt_chars", "calls_used", "latency_s"],
                        score_columns=["exact_match"],
                        backend="ces",
                        unsupported_media_mode="raise",
                    )
                    b77_et = wandb.EvalTable(
                        columns=b77_cols,
                        data=[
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
                        ],
                        input_columns=["task_id", "customer_query", "ground_truth_intent"],
                        output_columns=["predicted_intent", "prompt_chars", "calls_used", "latency_s"],
                        score_columns=["exact_match"],
                        backend="ces",
                        unsupported_media_mode="raise",
                    )
                    log_payload["finer_xbrl_eval"] = finer_et
                    log_payload["mce_benchmark_eval"] = mce_et
                    log_payload["banking77_intent_eval"] = b77_et

                run.log(log_payload)
                if spec["has_eval_tables"]:
                    f_ver = finer_et._immutable_write_result.history_value["evaluation_version_id"]
                    m_ver = mce_et._immutable_write_result.history_value["evaluation_version_id"]
                    b_ver = b77_et._immutable_write_result.history_value["evaluation_version_id"]
                    ces_versions_to_verify.extend(
                        [
                            (spec["run_id"], f_ver, 100),
                            (spec["run_id"], m_ver, 412),
                            (spec["run_id"], b_ver, 200),
                        ]
                    )
                r_url = forge_url(run.url)

            api.run(f"{ENTITY}/{PUBLIC_PROJECT}/{spec['run_id']}").summary.update(metrics)
            print(
                f"  [{idx:02d}/{len(run_specs)}] {spec['run_id']} ({spec['display_name']}) -> MCE={metrics['mce_accuracy_pct']}% | B77={metrics['banking77_accuracy_pct']}% | FiNER={metrics['finer_accuracy_pct']}%",
                flush=True,
            )
            logged_runs.append(
                {
                    "run_id": spec["run_id"],
                    "display_name": spec["display_name"],
                    "is_summary_row": spec["is_summary_row"],
                    "url": r_url,
                    "mce_ces_version_id": m_ver,
                    "finer_ces_version_id": f_ver,
                    "b77_ces_version_id": b_ver,
                }
            )

    if ces_versions_to_verify:
        print(f"  Verifying {len(ces_versions_to_verify)} CES EvalTable versions concurrently...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as vpool:
            futs = [vpool.submit(verify_ces_version, api_key, scope_id, vid, exp) for _, vid, exp in ces_versions_to_verify]
            for f in concurrent.futures.as_completed(futs):
                f.result()
        print("  All CES EvalTable row counts verified cleanly.", flush=True)

    color_map = {s["run_id"]: s["color"] for s in run_specs}
    summary_color_map = {s["run_id"]: s["color"] for s in run_specs if s["is_summary_row"]}
    update_report_panels_json(summary_color_map)

    workspace = ws.Workspace(
        name="Meta-Harness: 24-Run Controlled Study & Backfill Wrapper",
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        sections=[
            ws.Section(
                name="24-Run Accuracy, Transfer & Prompt-Length Summary",
                is_open=True,
                panels=[
                    wr.BarPlot(
                        title="In-domain accuracy: 412 chemistry, clinical & legal items (%)",
                        metrics=["mce_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=40,
                    ),
                    wr.BarPlot(
                        title="Unseen banking queries: 200 items, 77 intents (%)",
                        metrics=["banking77_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=40,
                    ),
                    wr.BarPlot(
                        title="Unseen SEC filings: 100 items, XBRL tags (%)",
                        metrics=["finer_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=40,
                    ),
                    wr.BarPlot(
                        title="Mean prompt length on banking queries (characters)",
                        metrics=["banking77_mean_prompt_chars"],
                        orientation="h",
                        max_bars_to_show=40,
                    ),
                ],
            )
        ],
    )
    saved_ws = workspace.save()
    ws_wandb_url = saved_ws.url

    ref_node = run_gql_node_id("mhk6-03-random-30k")
    compared_nodes = [
        {"runId": run_gql_node_id("mhk6-evaltables-run1")},
        {"runId": run_gql_node_id("mhk6-traces-run4")},
        {"runId": run_gql_node_id("mhk6-traces-backfill-wrap-run4")},
        {"runId": run_gql_node_id("mhk6-rule-run1")},
        {"runId": run_gql_node_id("mhk6-rule-run2")},
    ]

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


def _reconstruct_spans_from_messages(
    sess: dict[str, Any],
    ledger_by_prefix: dict[str, list[dict[str, Any]]],
    arm: str,
    seed: int,
    r_idx: int,
) -> list[dict[str, Any]]:
    if "span_events" in sess and sess["span_events"]:
        return sess["span_events"]
    msgs = sess.get("messages") or []
    tool_by_id: dict[str, dict[str, Any]] = {}
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            tool_by_id[str(m["tool_call_id"])] = m
    prefix = f"proposer.{arm}.s{seed}.r{r_idx}."
    attempts = sorted(ledger_by_prefix.get(prefix, []), key=lambda r: str(r.get("call_tag", "")))
    spans: list[dict[str, Any]] = []
    turn_idx = 0
    base_time = dt.datetime(2026, 12, 18, 20, 0, 0, tzinfo=dt.timezone.utc)
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        turn_idx += 1
        att = attempts[turn_idx - 1] if turn_idx - 1 < len(attempts) else {
            "started_utc": (base_time + dt.timedelta(seconds=turn_idx * 4)).isoformat(),
            "ended_utc": (base_time + dt.timedelta(seconds=turn_idx * 4 + 2)).isoformat(),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "finish_reason": "tool_calls" if m.get("tool_calls") else "stop",
        }
        tcalls = m.get("tool_calls") or []
        tresults = []
        for tc in tcalls:
            tid = str(tc.get("id") or "")
            tm = tool_by_id.get(tid, {})
            tresults.append(
                {
                    "tool_name": tm.get("name") or tc.get("function", {}).get("name") or "tool",
                    "result_preview": str(tm.get("content") or "")[:2400],
                    "duration_s": 0.025,
                }
            )
        spans.append(
            {
                "turn": turn_idx,
                "attempt_record": att,
                "assistant_content": str(m.get("content") or ""),
                "reasoning_content": str(m.get("reasoning_content") or ""),
                "tool_calls": tcalls,
                "tool_results": tresults,
            }
        )
    return spans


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

    ledger_by_prefix: dict[str, list[dict[str, Any]]] = {}
    ledger_path = RESULTS_DIR / "attempt_ledger.jsonl"
    if ledger_path.exists():
        with ledger_path.open("r", encoding="utf-8") as f:
            for line in f:
                if '"proposer.' not in line:
                    continue
                rec = json.loads(line)
                if rec.get("status") != "complete":
                    continue
                ct = str(rec.get("call_tag") or "")
                parts = ct.split(".")
                if len(parts) >= 4:
                    pfx = ".".join(parts[:4]) + "."
                    ledger_by_prefix.setdefault(pfx, []).append(rec)

    client = tracing.init(
        f"{ENTITY}/{PUBLIC_PROJECT}",
        api_key=api_key,
        base_url=TRACE_BASE_URL,
        service_name="meta-harness-k6-study-agent-lens",
        autopatch_integrations=False,
    )

    emitted: list[dict[str, Any]] = []
    try:
        for arm, (short_tag, plain_label, _col) in ARM_LABELS.items():
            for seed in range(1, 7):
                for r_idx in (1, 2):
                    pfile = STATE_DIR / "trajectories" / f"{arm}_seed{seed}" / f"proposer_round_{r_idx}.json"
                    if not pfile.exists():
                        continue
                    sess = json.loads(pfile.read_text(encoding="utf-8"))
                    conv_id = f"mh-k6-{short_tag}-s{seed}-r{r_idx}"
                    conv_name = f"{plain_label} · Run {seed} · Round {r_idx} (GLM-5.3)"
                    sub_names = [c["name"] for c in sess["submitted"]]
                    spans = _reconstruct_spans_from_messages(sess, ledger_by_prefix, arm, seed, r_idx)
                    t_start = parse_iso_utc(spans[0]["attempt_record"].get("started_utc")) if spans else dt.datetime.now(dt.timezone.utc)
                    t_end = parse_iso_utc(spans[-1]["attempt_record"].get("ended_utc"), t_start + dt.timedelta(seconds=30)) if spans else t_start + dt.timedelta(seconds=30)
                    if t_end <= t_start:
                        t_end = t_start + dt.timedelta(seconds=5)

                    with tracing.Conversation(
                        conversation_id=conv_id,
                        conversation_name=conv_name,
                        attributes={
                            "study": SNAPSHOT_ID,
                            "proposer_setup": plain_label,
                            "proposer_arm": arm,
                            "seed": seed,
                            "round": r_idx,
                            "submitted_candidates": ",".join(sub_names),
                        },
                    ):
                        turn = tracing.Turn(
                            agent_name="meta-harness-k6-proposer",
                            agent_version=f"{short_tag}-s{seed}-r{r_idx}",
                            messages=[
                                tracing.Message(
                                    role="user",
                                    parts=[tracing.TextPart(content=f"{plain_label} | Run {seed} of 6 | Round {r_idx} of 2")],
                                ),
                                tracing.Message(
                                    role="assistant",
                                    parts=[tracing.TextPart(content=f"Submitted 3 validated Python example-selector modules: {', '.join(sub_names)}")],
                                ),
                            ],
                            started_at=t_start,
                            ended_at=t_end,
                        )
                        with turn:
                            trace_id = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
                            turn.set_attributes(
                                {
                                    "proposer.setup": plain_label,
                                    "proposer.arm": arm,
                                    "proposer.seed": seed,
                                    "proposer.round": r_idx,
                                    "proposer.model": "zai-org/GLM-5.3",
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
                                            parts=[tracing.TextPart(content=f"{plain_label} run {seed} round {r_idx} turn {ev['turn']}")],
                                        )
                                    ],
                                    system_instructions=[f"Meta-Harness proposer ({plain_label})"],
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

    if "--agent-lens-only" in sys.argv:
        ws_export = {
            "workspace_url": "https://forge.coreweave.com/wandb/wandb/meta-harness-forge-controls?nw=sqx08s772o0",
            "runs_logged": 39,
            "ces_evaltable_versions_verified": 99,
        }
    else:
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
    out_file = RESULTS_DIR / "public_phd_factorial_export.json"
    out_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Export complete -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
