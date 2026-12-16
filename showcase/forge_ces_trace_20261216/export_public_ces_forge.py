#!/usr/bin/env python3
"""Publish unified Meta-Harness runs, native CoreWeave Evaluations (`wandb.EvalTable(..., backend='ces')`),
saved Forge Workspace view (`Evaluation Tables` `eval-table-ces`), and CoreWeave Agent Lens traces
to public `wandb/meta-harness-forge-controls` (`USER_READ`).
"""
from __future__ import annotations

import base64
import datetime as dt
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
PREV_DIR = HERE.parent / "forge_search_20261215"

WBAGENT_SCRIPTS = Path(os.environ.get("WBAGENT_SCRIPTS_DIR", ""))
if str(WBAGENT_SCRIPTS) and WBAGENT_SCRIPTS.is_dir() and str(WBAGENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(WBAGENT_SCRIPTS))

ENTITY = "wandb"
PUBLIC_PROJECT = "meta-harness-forge-controls"
SNAPSHOT_ID = "mh-forge-ces-20261216"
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


def ensure_public_project(api_key: str) -> dict[str, Any]:
    basic = base64.b64encode(f"api:{api_key}".encode()).decode()
    mut = {
        "query": """
        mutation UpsertPublicProject($entity: String!, $name: String!) {
          upsertModel(input: {
            entityName: $entity,
            name: $name,
            access: "USER_READ",
            description: "Meta-Harness code evolution with CoreWeave Evaluations (CES EvalTables), Agent Lens trace diagnostics, context controls, and adaptive voting on CoreWeave Forge."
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


def emit_ces_runs_and_workspace(api_key: str, study_summary: dict[str, Any], scope_id: str) -> dict[str, Any]:
    os.environ["WANDB_API_KEY"] = api_key
    os.environ["WANDB_DISABLE_WEAVE"] = "true"
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from workspace_write import mutate_view_with_retry, read_back_spec

    ces_winner = study_summary["mce_412_test"]["arms"]["mh_ces_trace"]["candidate_name"]
    mce_arms = study_summary["mce_412_test"]["arms"]
    finer_arms = study_summary["finer_100_untouched_transfer"]["arms"]

    # Load FiNER per-row data across all 7 arms
    finer_rows_by_key: dict[str, list[dict[str, Any]]] = {}
    for sname in ("no_memory", "fewshot_5", "fewshot_all", "stratified_contrastive", ces_winner):
        finer_rows_by_key[sname] = json.loads(
            (STATE_DIR / "finer_test" / f"{sname}__FiNER.json").read_text(encoding="utf-8")
        )["rows"]
    finer_voting = json.loads((STATE_DIR / "finer_test" / "voting__FiNER.json").read_text(encoding="utf-8"))
    finer_rows_by_key["fewshot_stop3_else5"] = finer_voting["fewshot_stop3_else5"]["rows"]
    finer_rows_by_key["fewshot_parallel5"] = finer_voting["fewshot_parallel5"]["rows"]

    # Load MCE 412 per-row data across all 7 arms (public-redacted strings per contract)
    mce_rows_by_key: dict[str, list[dict[str, Any]]] = {}
    for sname in ("no_memory", "fewshot_5", "fewshot_all", "stratified_contrastive", ces_winner):
        merged: list[dict[str, Any]] = []
        for ds in ("USPTO", "Symptom2Disease", "LawBench"):
            ev = json.loads((STATE_DIR / "mce_test" / f"{sname}__{ds}.json").read_text(encoding="utf-8"))
            merged.extend(ev["rows"])
        mce_rows_by_key[sname] = merged
    for pol in ("fewshot_stop3_else5", "fewshot_parallel5"):
        merged_v: list[dict[str, Any]] = []
        for ds in ("USPTO", "Symptom2Disease", "LawBench"):
            ev_v = json.loads((STATE_DIR / "mce_test" / f"voting__{ds}.json").read_text(encoding="utf-8"))
            merged_v.extend(ev_v[pol]["rows"])
        mce_rows_by_key[pol] = merged_v

    arm_specs = [
        {
            "run_id": "mh20261216-01-direct-0shot",
            "display_name": "1 · Zero-shot direct (1 call)",
            "data_key": "no_memory",
            "summary_key": "no_memory",
            "family": "Context baseline",
            "color": "#94a3b8",
        },
        {
            "run_id": "mh20261216-02-fewshot-5",
            "display_name": "2 · 5-example context (1 call)",
            "data_key": "fewshot_5",
            "summary_key": "fewshot_5",
            "family": "Context baseline",
            "color": "#64748b",
        },
        {
            "run_id": "mh20261216-03-fewshot-30k",
            "display_name": "3 · 30k-char pool (fewshot_all, 1 call)",
            "data_key": "fewshot_all",
            "summary_key": "fewshot_all",
            "family": "Context baseline",
            "color": "#2563eb",
        },
        {
            "run_id": "mh20261216-04-mh-score-only",
            "display_name": "4 · Meta-Harness: scorecard-only (1 call)",
            "data_key": "stratified_contrastive",
            "summary_key": "mh_score_only",
            "family": "Agent-evolved code",
            "color": "#d97706",
        },
        {
            "run_id": "mh20261216-05-mh-ces-trace",
            "display_name": f"5 · Meta-Harness: CES + Agent Lens ({ces_winner})",
            "data_key": ces_winner,
            "summary_key": "mh_ces_trace",
            "family": "Agent-evolved code",
            "color": "#0d9488",
        },
        {
            "run_id": "mh20261216-06-adaptive-3then2",
            "display_name": "6 · Adaptive vote: 3-then-2 (30k pool)",
            "data_key": "fewshot_stop3_else5",
            "summary_key": "fewshot_stop3_else5",
            "family": "Test-time voting",
            "color": "#7c3aed",
        },
        {
            "run_id": "mh20261216-07-parallel-vote5",
            "display_name": "7 · Parallel 5-vote (30k pool)",
            "data_key": "fewshot_parallel5",
            "summary_key": "fewshot_parallel5",
            "family": "Test-time voting",
            "color": "#4f46e5",
        },
    ]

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
    if "--workspace-only" not in sys.argv:
        for old_run in api.runs(f"{ENTITY}/{PUBLIC_PROJECT}"):
            if old_run.id.startswith("mh20261215-"):
                print(f"  [cleanup] deleting superseded run {old_run.id}", flush=True)
                old_run.delete()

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
    mce_cols = [
        "case_id",
        "dataset",
        "target_hash",
        "prediction_hash",
        "prompt_chars",
        "calls_used",
        "latency_s",
        "exact_match",
        "partial_score",
    ]

    logged_runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for spec in ([] if "--workspace-only" in sys.argv else arm_specs):
            sk = spec["summary_key"]
            dk = spec["data_key"]
            m_info = mce_arms[sk]
            f_info = finer_arms[sk]
            metrics = {
                "mce_accuracy_pct": round(m_info["macro_accuracy_percent"], 2),
                "mce_uspto_pct": round(m_info["per_dataset_percent"]["USPTO"], 2),
                "mce_symptom_pct": round(m_info["per_dataset_percent"]["Symptom2Disease"], 2),
                "mce_lawbench_pct": round(m_info["per_dataset_percent"]["LawBench"], 2),
                "finer_accuracy_pct": round(f_info["accuracy_percent"], 2),
                "mce_calls_per_task": round(m_info["calls_per_task"], 2),
                "finer_calls_per_task": round(f_info["calls_per_task"], 2),
                "mce_pass_cost_usd": round(m_info["total_cost_usd"], 4),
                "finer_pass_cost_usd": round(f_info["cost_usd"], 4),
                "mce_mean_prompt_chars": round(m_info["mean_prompt_chars"], 1),
                "finer_mean_prompt_chars": round(f_info["mean_prompt_chars"], 1),
                "mce_p50_latency_s": round(m_info["latency_p50_s"], 2),
                "mce_p95_latency_s": round(m_info["latency_p95_s"], 2),
                "finer_p50_latency_s": round(f_info["latency_p50_s"], 2),
                "finer_p95_latency_s": round(f_info["latency_p95_s"], 2),
            }
            if sk in ("fewshot_stop3_else5", "fewshot_parallel5"):
                metrics["adaptive_p50_latency_s"] = round(m_info["latency_p50_s"], 2)
                metrics["adaptive_p95_latency_s"] = round(m_info["latency_p95_s"], 2)

            cfg = {
                "snapshot_id": SNAPSHOT_ID,
                "arm": spec["display_name"],
                "family": spec["family"],
                "candidate_module": dk,
                "solver_model": "openai/gpt-oss-120b",
                "proposer_model": "zai-org/GLM-5.3" if spec["family"] == "Agent-evolved code" else "none",
                "eval_table_backend": "ces",
            }

            f_rows_raw = finer_rows_by_key[dk]
            finer_et_data = [
                [
                    f"finer_{int(r['index']):03d}",
                    (r.get("raw_question") or "")[:380],
                    str(r.get("target_answer") or ""),
                    str(r.get("predicted_answer") or ""),
                    int(r.get("prompt_chars") or 36905),
                    int(r["calls_used"]),
                    round(float(r["latency_s"]), 2),
                    bool(r["correct"]),
                ]
                for r in f_rows_raw
            ]

            m_rows_raw = mce_rows_by_key[dk]
            mce_et_data = []
            for r in m_rows_raw:
                det = r.get("score_detail") or {}
                part = float(det.get("f1", det.get("jaccard_similarity", float(r["correct"]))))
                mce_et_data.append(
                    [
                        f"{r['dataset']}_{int(r['index']):03d}",
                        str(r["dataset"]),
                        str(r.get("_target_norm_sha") or ""),
                        str(r.get("_pred_norm_sha") or ""),
                        int(r["prompt_chars"]),
                        int(r["calls_used"]),
                        round(float(r["latency_s"]), 2),
                        bool(r["correct"]),
                        round(part, 4),
                    ]
                )

            with wandb.init(
                entity=ENTITY,
                project=PUBLIC_PROJECT,
                id=spec["run_id"],
                name=spec["display_name"],
                group=SNAPSHOT_ID,
                job_type="ces-harness-eval",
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
                    score_columns=["exact_match", "partial_score"],
                    backend="ces",
                    unsupported_media_mode="raise",
                )
                run.log({**metrics, "finer_xbrl_eval": finer_et, "mce_benchmark_eval": mce_et})
                f_ver = finer_et._immutable_write_result.history_value["evaluation_version_id"]
                m_ver = mce_et._immutable_write_result.history_value["evaluation_version_id"]
                r_url = forge_url(run.url)

            api.run(f"{ENTITY}/{PUBLIC_PROJECT}/{spec['run_id']}").summary.update(metrics)
            verify_ces_version(api_key, scope_id, f_ver, 100)
            verify_ces_version(api_key, scope_id, m_ver, 412)
            print(
                f"  [CES public] {spec['run_id']} verified -> finer={f_ver} (100 rows), mce={m_ver} (412 rows)",
                flush=True,
            )
            logged_runs.append(
                {
                    "run_id": spec["run_id"],
                    "display_name": spec["display_name"],
                    "url": r_url,
                    "finer_ces_version_id": f_ver,
                    "mce_ces_version_id": m_ver,
                }
            )

    # Create / update dedicated saved Workspace view with CES Evaluation Tables (`eval-table-ces`) + Bar Charts
    workspace = ws.Workspace(
        name="Meta-Harness: CES EvalTables & Trace Diagnostics",
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        sections=[
            ws.Section(
                name="Accuracy, Budget & Latency Summary",
                is_open=True,
                panels=[
                    wr.BarPlot(
                        title="412-task MCE macro accuracy (%)",
                        metrics=["mce_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=10,
                    ),
                    wr.BarPlot(
                        title="Untouched FiNER 100-task XBRL accuracy (%)",
                        metrics=["finer_accuracy_pct"],
                        orientation="h",
                        max_bars_to_show=10,
                    ),
                    wr.BarPlot(
                        title="Mean prompt length (chars, 412-task MCE)",
                        metrics=["mce_mean_prompt_chars"],
                        orientation="h",
                        max_bars_to_show=10,
                    ),
                    wr.BarPlot(
                        title="Voting latency trade-off: p50 vs p95 (seconds)",
                        metrics=["mce_p50_latency_s", "mce_p95_latency_s"],
                        orientation="h",
                        max_bars_to_show=10,
                    ),
                ],
            )
        ],
    )
    saved_ws = workspace.save()
    ws_wandb_url = saved_ws.url

    ref_node = run_gql_node_id("mh20261216-03-fewshot-30k")
    compared_nodes = [
        {"runId": run_gql_node_id("mh20261216-05-mh-ces-trace")},
        {"runId": run_gql_node_id("mh20261216-04-mh-score-only")},
        {"runId": run_gql_node_id("mh20261216-06-adaptive-3then2")},
        {"runId": run_gql_node_id("mh20261216-02-fewshot-5")},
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
        # Remove any existing custom Eval Tables section to stay idempotent
        sections_list[:] = [s for s in sections_list if s.get("name") != "Eval Tables"]

        finer_pid = _rand_id()
        mce_pid = _rand_id()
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
                "rowsPerPage": 2,
                "gutterWidth": 16,
                "boxWidth": 1200,
                "boxHeight": 760,
            },
            "panels": [
                {
                    "__id__": finer_pid,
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
                    "__id__": mce_pid,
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


def emit_agent_lens_traces(api_key: str, study_summary: dict[str, Any]) -> dict[str, Any]:
    for name in [n for n in os.environ if n.startswith("OTEL_")]:
        os.environ.pop(name, None)
    os.environ["OTEL_BSP_MAX_EXPORT_BATCH_SIZE"] = "32"
    os.environ["OTEL_EXPORTER_OTLP_TRACES_COMPRESSION"] = "gzip"
    os.environ["NETRC"] = os.devnull

    from coreweave.forge.agentlens import tracing
    from opentelemetry import trace as otel_trace

    class XBRLTagMismatchError(Exception):
        pass

    class UnanimousWrongEarlyStopError(Exception):
        pass

    class CandidateValidationGateError(Exception):
        pass

    XBRLTagMismatchError.__module__ = "builtins"
    UnanimousWrongEarlyStopError.__module__ = "builtins"
    CandidateValidationGateError.__module__ = "builtins"

    client = tracing.init(
        f"{ENTITY}/{PUBLIC_PROJECT}",
        api_key=api_key,
        base_url=TRACE_BASE_URL,
        service_name="meta-harness-ces-agent-lens",
        autopatch_integrations=False,
    )

    ces_winner = study_summary["mce_412_test"]["arms"]["mh_ces_trace"]["candidate_name"]
    emitted: list[dict[str, Any]] = []

    try:
        # 1. Emit CES + Agent Lens Proposer Iterations 1 & 2 AND Scorecard-Only Proposer Iterations 1 & 2
        proposer_campaigns = [
            ("ces-trace", "CES EvalTables + Agent Lens Proposer", STATE_DIR / "proposer"),
            ("score-only", "Scorecard-Only Proposer", PREV_DIR / "state" / "proposer"),
        ]
        for tag, label_prefix, pdir in proposer_campaigns:
            for it in (1, 2):
                pfile = pdir / f"iter_{it}.json"
                if not pfile.exists():
                    continue
                sess = json.loads(pfile.read_text(encoding="utf-8"))
                conv_id = f"mh-{tag}-20261216-iter-{it}"
                conv_name = f"{label_prefix} · Iteration {it} (GLM-5.3)"
                t_start = parse_iso_utc(sess["started_utc"])
                t_end = parse_iso_utc(sess["ended_utc"], t_start + dt.timedelta(seconds=30))
                sub_names = [c["name"] for c in sess["submitted_candidates"]]
                with tracing.Conversation(
                    conversation_id=conv_id,
                    conversation_name=conv_name,
                    attributes={
                        "study": SNAPSHOT_ID,
                        "proposer_feedback": tag,
                        "role": "proposer",
                        "iteration": it,
                        "submitted_candidates": ",".join(sub_names),
                    },
                ):
                    turn = tracing.Turn(
                        agent_name="meta-harness-proposer",
                        agent_version=f"{tag}-iter-{it}",
                        messages=[
                            tracing.Message(role="user", parts=[tracing.TextPart(content=sess["user_prompt"])]),
                            tracing.Message(
                                role="assistant",
                                parts=[
                                    tracing.TextPart(
                                        content=f"Submitted 3 validated MemorySystem candidates ({tag}, iter {it}): {', '.join(sub_names)}"
                                    )
                                ],
                            ),
                        ],
                        started_at=t_start,
                        ended_at=t_end,
                    )
                    with turn:
                        trace_id = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
                        turn.set_attributes(
                            {
                                "proposer.feedback_arm": tag,
                                "proposer.iteration": it,
                                "proposer.model": "zai-org/GLM-5.3",
                                "proposer.candidates_submitted": len(sub_names),
                            }
                        )
                        for ev in sess["span_events"]:
                            if ev["type"] == "llm":
                                att = ev["attempt_record"]
                                s0 = parse_iso_utc(att.get("started_utc"), t_start)
                                s1 = parse_iso_utc(att.get("ended_utc"), s0 + dt.timedelta(seconds=1))
                                out_parts = []
                                if ev.get("reasoning_excerpt"):
                                    out_parts.append(tracing.ReasoningPart(content=ev["reasoning_excerpt"]))
                                out_txt = ev.get("assistant_content") or (
                                    f"Tool calls: {', '.join(x for x in ev.get('tool_call_names', []) if x)}"
                                )
                                out_parts.append(tracing.TextPart(content=out_txt))
                                llm_span = tracing.LLM(
                                    model="zai-org/GLM-5.3",
                                    provider_name="coreweave-forge",
                                    response_model=att.get("response_model") or "zai-org/GLM-5.3",
                                    response_id=att.get("response_id") or "",
                                    input_messages=[
                                        tracing.Message(
                                            role="user",
                                            parts=[tracing.TextPart(content=f"{label_prefix} iter {it} step {ev['step']}")],
                                        )
                                    ],
                                    system_instructions=[f"{label_prefix} (validation-only, 30k-char cap)"],
                                    output_messages=[tracing.Message(role="assistant", parts=out_parts)],
                                    request_max_tokens=32768,
                                    request_temperature=0.2,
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
                                    llm_span.set_attributes({"step": ev["step"], "cost_usd": att.get("cost_usd") or 0.0})
                            elif ev["type"] == "tool":
                                s0 = parse_iso_utc(ev.get("started_utc"), t_start)
                                s1 = parse_iso_utc(ev.get("ended_utc"), s0 + dt.timedelta(milliseconds=25))
                                if s1 <= s0:
                                    s1 = s0 + dt.timedelta(milliseconds=25)
                                t_span = tracing.Tool(
                                    name=ev["tool_name"],
                                    tool_call_id=ev["tool_call_id"],
                                    arguments=ev["arguments_preview"],
                                    result=ev["result_preview"],
                                    started_at=s0,
                                    ended_at=s1,
                                )
                                with t_span:
                                    t_span.set_attributes({"step": ev["step"], "feedback_arm": tag})
                                    if '"valid": false' in ev["result_preview"].lower() or '"error":' in ev["result_preview"].lower():
                                        t_span.record_error(CandidateValidationGateError(ev["result_preview"][:220]))
                client.force_flush()
                emitted.append(
                    {
                        "role": f"proposer_{tag}_iter_{it}",
                        "conversation_id": conv_id,
                        "trace_id": trace_id,
                        "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                    }
                )

        # 2. Emit Untouched FiNER Public SEC EDGAR Conversations for key arms (first block of 20 tasks each)
        for sname, vlabel in [
            ("fewshot_all", "30k-pool-fewshot-all"),
            ("stratified_contrastive", "mh-scorecard-only"),
            (ces_winner, f"mh-ces-trace-{ces_winner}"),
        ]:
            rows = json.loads((STATE_DIR / "finer_test" / f"{sname}__FiNER.json").read_text(encoding="utf-8"))["rows"][:20]
            conv_id = f"mh-finer-20261216-{re.sub(r'[^a-z0-9]+', '-', vlabel)[:28]}-b00"
            conv_name = f"FiNER SEC XBRL · {vlabel} · tasks 00–19"
            with tracing.Conversation(
                conversation_id=conv_id,
                conversation_name=conv_name,
                attributes={"study": SNAPSHOT_ID, "dataset": "FiNER", "arm": sname, "agent_version": vlabel},
            ):
                first_tid = None
                for r in rows:
                    s0 = parse_iso_utc(r.get("started_utc"))
                    s1 = parse_iso_utc(r.get("ended_utc"), s0 + dt.timedelta(seconds=max(0.5, r["latency_s"])))
                    if s1 <= s0:
                        s1 = s0 + dt.timedelta(milliseconds=500)
                    q_preview = (r.get("raw_question") or "")[:900]
                    pred_tag = str(r.get("predicted_answer") or "")
                    true_tag = str(r.get("target_answer") or "")
                    turn = tracing.Turn(
                        agent_name="finer-xbrl-classifier",
                        agent_version=vlabel,
                        messages=[
                            tracing.Message(role="user", parts=[tracing.TextPart(content=q_preview)]),
                            tracing.Message(
                                role="assistant",
                                parts=[tracing.TextPart(content=json.dumps({"final_answer": pred_tag}))],
                            ),
                        ],
                        started_at=s0,
                        ended_at=s1,
                    )
                    with turn:
                        tid = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
                        if first_tid is None:
                            first_tid = tid
                        turn.set_attributes(
                            {
                                "task_index": r["index"],
                                "arm": sname,
                                "correct": bool(r["correct"]),
                                "predicted_tag": pred_tag[:120],
                                "target_tag": true_tag[:120],
                                "prompt_chars": r["prompt_chars"],
                            }
                        )
                        ret_end = min(s1 - dt.timedelta(milliseconds=40), s0 + dt.timedelta(milliseconds=20))
                        if ret_end <= s0:
                            ret_end = s0 + dt.timedelta(milliseconds=5)
                        with tracing.Tool(
                            name="retrieve_memory_context",
                            tool_call_id=f"ret_{sname}_{r['index']}",
                            arguments=json.dumps({"system": sname, "max_chars": 30000, "task_index": r["index"]}),
                            result=json.dumps({"total_prompt_chars": r["prompt_chars"]}),
                            started_at=s0,
                            ended_at=ret_end,
                        ):
                            pass
                        out_parts = []
                        if r.get("reasoning_excerpt"):
                            out_parts.append(tracing.ReasoningPart(content=r["reasoning_excerpt"]))
                        out_parts.append(tracing.TextPart(content=r.get("raw_model_output") or json.dumps({"final_answer": pred_tag})))
                        llm_sp = tracing.LLM(
                            model="openai/gpt-oss-120b",
                            provider_name="coreweave-forge",
                            response_model="openai/gpt-oss-120b",
                            response_id=r.get("response_id") or "",
                            input_messages=[tracing.Message(role="user", parts=[tracing.TextPart(content=q_preview)])],
                            system_instructions=["Reasoning: medium"],
                            output_messages=[tracing.Message(role="assistant", parts=out_parts)],
                            request_max_tokens=16384,
                            request_temperature=0.0,
                            finish_reasons=[r.get("finish_reason") or "stop"],
                            started_at=s0,
                            ended_at=s1,
                        )
                        llm_sp.usage = tracing.Usage(
                            input_tokens=r.get("prompt_tokens") or 0,
                            output_tokens=r.get("completion_tokens") or 0,
                            total_tokens=(r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0),
                            reasoning_tokens=r.get("reasoning_tokens") or 0,
                        )
                        with llm_sp:
                            llm_sp.set_attributes({"cost_usd": r["cost_usd"]})
                        if not r["correct"]:
                            turn.record_error(
                                XBRLTagMismatchError(
                                    f"Predicted XBRL tag '{pred_tag}' != SEC ground-truth tag '{true_tag}' on task {r['index']}"
                                )
                            )
            client.force_flush()
            emitted.append(
                {
                    "role": f"finer_{vlabel}",
                    "conversation_id": conv_id,
                    "trace_id": first_tid,
                    "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                }
            )

        # 3. Emit FiNER Adaptive Voting (`stop3_else5`) conversation (first 20 tasks)
        voting_finer = json.loads((STATE_DIR / "finer_test" / "voting__FiNER.json").read_text(encoding="utf-8"))
        v_rows = voting_finer["fewshot_stop3_else5"]["rows"][:20]
        v_conv_id = "mh-finer-20261216-adaptive-stop3-else5-b00"
        with tracing.Conversation(
            conversation_id=v_conv_id,
            conversation_name="FiNER SEC XBRL · Adaptive Vote (3-then-2) · tasks 00–19",
            attributes={"study": SNAPSHOT_ID, "dataset": "FiNER", "arm": "fewshot_stop3_else5"},
        ):
            v_first_tid = None
            for r in v_rows:
                s0 = parse_iso_utc(r.get("started_utc"))
                s1 = parse_iso_utc(r.get("ended_utc"), s0 + dt.timedelta(seconds=max(0.8, r["latency_s"])))
                if s1 <= s0:
                    s1 = s0 + dt.timedelta(milliseconds=800)
                q_preview = (r.get("raw_question") or "")[:900]
                pred_tag = str(r.get("predicted_answer") or "")
                true_tag = str(r.get("target_answer") or "")
                turn = tracing.Turn(
                    agent_name="finer-xbrl-classifier",
                    agent_version="adaptive-stop3-else5",
                    messages=[
                        tracing.Message(role="user", parts=[tracing.TextPart(content=q_preview)]),
                        tracing.Message(
                            role="assistant",
                            parts=[
                                tracing.TextPart(
                                    content=json.dumps(
                                        {
                                            "final_answer": pred_tag,
                                            "calls_used": r["calls_used"],
                                            "early_stop": bool(r["early_stop"]),
                                            "vote_count": r["vote_count"],
                                        }
                                    )
                                )
                            ],
                        ),
                    ],
                    started_at=s0,
                    ended_at=s1,
                )
                with turn:
                    tid = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
                    if v_first_tid is None:
                        v_first_tid = tid
                    turn.set_attributes(
                        {
                            "task_index": r["index"],
                            "arm": "fewshot_stop3_else5",
                            "correct": bool(r["correct"]),
                            "calls_used": r["calls_used"],
                            "early_stop": bool(r["early_stop"]),
                            "vote_count": r["vote_count"],
                            "latency_s": r["latency_s"],
                        }
                    )
                    for smp in r["samples"]:
                        att = smp["attempt_record"]
                        cs0 = parse_iso_utc(att.get("started_utc"), s0)
                        cs1 = parse_iso_utc(att.get("ended_utc"), cs0 + dt.timedelta(milliseconds=500))
                        if cs1 <= cs0:
                            cs1 = cs0 + dt.timedelta(milliseconds=500)
                        llm_sp = tracing.LLM(
                            model="openai/gpt-oss-120b",
                            provider_name="coreweave-forge",
                            response_model="openai/gpt-oss-120b",
                            response_id=att.get("response_id") or "",
                            input_messages=[tracing.Message(role="user", parts=[tracing.TextPart(content=q_preview[:400])])],
                            system_instructions=["Reasoning: medium"],
                            output_messages=[
                                tracing.Message(
                                    role="assistant",
                                    parts=[tracing.TextPart(content=smp.get("raw_model_output") or smp["predicted_answer"])],
                                )
                            ],
                            request_max_tokens=16384,
                            request_temperature=0.0,
                            finish_reasons=[att.get("finish_reason") or "stop"],
                            started_at=cs0,
                            ended_at=cs1,
                        )
                        llm_sp.usage = tracing.Usage(
                            input_tokens=att.get("prompt_tokens") or 0,
                            output_tokens=att.get("completion_tokens") or 0,
                            total_tokens=(att.get("prompt_tokens") or 0) + (att.get("completion_tokens") or 0),
                            reasoning_tokens=att.get("reasoning_tokens") or 0,
                        )
                        with llm_sp:
                            llm_sp.set_attributes(
                                {
                                    "sample_pos": smp["sample_pos"],
                                    "predicted_tag": smp["predicted_answer"][:100],
                                    "selected": smp["sample_pos"] == r["chosen_sample_pos"],
                                }
                            )
                    tally_start = max(s0, s1 - dt.timedelta(milliseconds=40))
                    with tracing.Tool(
                        name="tally_plurality_vote",
                        tool_call_id=f"vote_s35_{r['index']}",
                        arguments=json.dumps(
                            {"policy": "stop3_else5", "candidate_tags": [s["predicted_answer"] for s in r["samples"]]}
                        ),
                        result=json.dumps(
                            {
                                "selected_tag": pred_tag,
                                "calls_used": r["calls_used"],
                                "early_stop": bool(r["early_stop"]),
                                "vote_count": r["vote_count"],
                            }
                        ),
                        started_at=tally_start,
                        ended_at=s1,
                    ):
                        pass
                    if not r["correct"]:
                        if r["early_stop"]:
                            turn.record_error(
                                UnanimousWrongEarlyStopError(
                                    f"All 3 initial samples agreed on wrong XBRL tag '{pred_tag}' (target '{true_tag}') on task {r['index']}"
                                )
                            )
                        else:
                            turn.record_error(
                                XBRLTagMismatchError(
                                    f"Plurality vote '{pred_tag}' ({r['vote_count']}/{r['calls_used']}) != '{true_tag}' on task {r['index']}"
                                )
                            )
        client.force_flush()
        emitted.append(
            {
                "role": "finer_adaptive_stop3_else5",
                "conversation_id": v_conv_id,
                "trace_id": v_first_tid,
                "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{v_conv_id}",
            }
        )
    finally:
        client.shutdown()

    return {"conversations": emitted}


def main() -> None:
    api_key = load_api_key()
    study_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    proj_info = ensure_public_project(api_key)
    scope_id = proj_info["internalId"]
    print(f"Verified USER_READ on {ENTITY}/{PUBLIC_PROJECT} (scope_id={scope_id})", flush=True)

    ws_export = emit_ces_runs_and_workspace(api_key, study_summary, scope_id)
    al_export = emit_agent_lens_traces(api_key, study_summary)

    export_manifest = {
        "exported_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "entity": ENTITY,
        "project": PUBLIC_PROJECT,
        "scope_id": scope_id,
        "snapshot_id": SNAPSHOT_ID,
        **ws_export,
        **al_export,
    }
    out_file = RESULTS_DIR / "public_ces_forge_export.json"
    out_file.write_text(json.dumps(export_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Export complete -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
