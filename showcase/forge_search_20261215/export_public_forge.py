#!/usr/bin/env python3
"""Publish public-safe Meta-Harness runs, Weave EvalTables, saved Forge Workspace,
and CoreWeave Agent Lens conversations/spans to `wandb/meta-harness-forge-controls` (`USER_READ`).

Reads completed local artifacts only (zero inference calls).
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import shlex
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
CODEX_OUT = Path(os.environ.get("MH_CONTROLS_OUTPUTS_DIR", str(HERE / "controls_outputs")))
CODEX_WORK = Path(os.environ.get("MH_CONTROLS_WORK_DIR", str(HERE / "controls_work")))

ENTITY = "wandb"
PUBLIC_PROJECT = "meta-harness-forge-controls"
SNAPSHOT_ID = "mh-forge-20261215"
TRACE_BASE_URL = "https://trace.wandb.ai"


def load_api_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    env_path = os.environ.get("WANDB_ENV_FILE")
    if env_path and Path(env_path).exists():
        for line in Path(env_path).read_text().splitlines():
            name, sep, raw = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() == "WANDB_API_KEY":
                tokens = shlex.split(raw, comments=True)
                if len(tokens) == 1:
                    return tokens[0]
    raise RuntimeError("Set WANDB_API_KEY in the environment before running.")


def parse_iso_utc(s: str | None, fallback: dt.datetime | None = None) -> dt.datetime:
    if not s:
        return fallback or dt.datetime.now(dt.timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d


def ensure_public_project(api_key: str) -> dict[str, Any]:
    basic = base64.b64encode(f"api:{api_key}".encode()).decode()
    mut = {
        "query": """
        mutation UpsertPublicProject($entity: String!, $name: String!) {
          upsertModel(input: {
            entityName: $entity,
            name: $name,
            access: "USER_READ",
            description: "Public controls, adaptive early-stopping voting, and validation-only Meta-Harness search benchmarks on CoreWeave Forge & Agent Lens."
          }) {
            model { id name access }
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

    # Verify unauthenticated readback
    unauth = {
        "query": "query($e: String!, $p: String!) { project(entityName: $e, name: $p) { id name access } }",
        "variables": {"e": ENTITY, "p": PUBLIC_PROJECT},
    }
    req2 = urllib.request.Request(
        "https://api.wandb.ai/graphql",
        data=json.dumps(unauth).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req2, timeout=20) as r2:
        u = json.loads(r2.read().decode())
    proj_info = (u.get("data") or {}).get("project") or {}
    if proj_info.get("access") != "USER_READ":
        raise RuntimeError(f"Expected USER_READ on {ENTITY}/{PUBLIC_PROJECT}, got: {u}")
    return proj_info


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


def emit_agent_lens_traces(api_key: str, search_summary: dict[str, Any]) -> dict[str, Any]:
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
        service_name="meta-harness-forge-showcase",
        autopatch_integrations=False,
    )

    emitted_conversations: list[dict[str, Any]] = []
    selected_name = search_summary["validation_search"]["selected_candidate"]["system"]

    try:
        # 1. Emit Proposer Iteration 1 & Iteration 2 conversations
        for it in (1, 2):
            sess = json.loads((STATE_DIR / "proposer" / f"iter_{it}.json").read_text(encoding="utf-8"))
            conv_id = f"mh-proposer-20261215-iter-{it}"
            conv_name = f"Meta-Harness Proposer · Iteration {it} (GLM-5.3)"
            t_start = parse_iso_utc(sess["started_utc"])
            t_end = parse_iso_utc(sess["ended_utc"], t_start + dt.timedelta(seconds=30))
            submitted_names = [c["name"] for c in sess["submitted_candidates"]]
            with tracing.Conversation(
                conversation_id=conv_id,
                conversation_name=conv_name,
                attributes={
                    "study": "meta-harness-forge-20261215",
                    "role": "proposer",
                    "iteration": it,
                    "submitted_candidates": ",".join(submitted_names),
                },
            ):
                turn = tracing.Turn(
                    agent_name="meta-harness-proposer",
                    agent_version=f"iter-{it}",
                    messages=[
                        tracing.Message(
                            role="user",
                            parts=[tracing.TextPart(content=sess["user_prompt"])],
                        ),
                        tracing.Message(
                            role="assistant",
                            parts=[
                                tracing.TextPart(
                                    content=f"Submitted 3 validated MemorySystem candidates for Iteration {it}: {', '.join(submitted_names)}"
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
                            "proposer.iteration": it,
                            "proposer.model": "zai-org/GLM-5.3",
                            "proposer.candidates_submitted": len(submitted_names),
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
                                        parts=[tracing.TextPart(content=f"Iteration {it} step {ev['step']}")],
                                    )
                                ],
                                system_instructions=["Meta-Harness Proposer Agent (validation-only, 30k-char cap)"],
                                output_messages=[tracing.Message(role="assistant", parts=out_parts)],
                                request_max_tokens=16384,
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
                                t_span.set_attributes({"step": ev["step"]})
                                if '"valid": false' in ev["result_preview"].lower() or '"error":' in ev["result_preview"].lower():
                                    t_span.record_error(
                                        CandidateValidationGateError(ev["result_preview"][:220])
                                    )
            client.force_flush()
            emitted_conversations.append(
                {
                    "role": f"proposer_iter_{it}",
                    "conversation_id": conv_id,
                    "trace_id": trace_id,
                    "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                }
            )

        # 2. Emit Untouched FiNER Public SEC EDGAR Conversations across all 5 arms
        finer_1call_arms = [
            ("no_memory", "0-shot-direct"),
            ("fewshot_all", "fewshot-30k-1call"),
            (selected_name, f"meta-harness-{selected_name}"),
        ]
        for sname, version_label in finer_1call_arms:
            data = json.loads((STATE_DIR / "finer_test" / f"{sname}__FiNER.json").read_text(encoding="utf-8"))
            rows = data["rows"]
            # Emit 5 conversations of 20 tasks each (100 tasks total per arm)
            for chunk_idx in range(0, 100, 20):
                chunk = rows[chunk_idx : chunk_idx + 20]
                conv_id = f"mh-finer-20261215-{sname}-b{chunk_idx//20:02d}"
                conv_name = f"FiNER XBRL · {version_label} · tasks {chunk_idx:02d}–{chunk_idx+19:02d}"
                with tracing.Conversation(
                    conversation_id=conv_id,
                    conversation_name=conv_name,
                    attributes={
                        "study": "meta-harness-forge-20261215",
                        "dataset": "FiNER",
                        "arm": sname,
                        "agent_version": version_label,
                        "block_correct": sum(r["correct"] for r in chunk),
                        "block_tasks": len(chunk),
                    },
                ):
                    first_trace = None
                    for r in chunk:
                        s0 = parse_iso_utc(r.get("started_utc"))
                        s1 = parse_iso_utc(r.get("ended_utc"), s0 + dt.timedelta(seconds=max(0.5, r["latency_s"])))
                        if s1 <= s0:
                            s1 = s0 + dt.timedelta(milliseconds=500)
                        q_preview = (r.get("raw_question") or "")[:900]
                        pred_tag = r.get("predicted_answer") or ""
                        true_tag = r.get("target_answer") or ""
                        turn = tracing.Turn(
                            agent_name="finer-xbrl-classifier",
                            agent_version=version_label,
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
                            if first_trace is None:
                                first_trace = tid
                            turn.set_attributes(
                                {
                                    "task_index": r["index"],
                                    "arm": sname,
                                    "correct": bool(r["correct"]),
                                    "predicted_tag": pred_tag[:120],
                                    "target_tag": true_tag[:120],
                                    "prompt_chars": r["prompt_chars"],
                                    "calls_used": r["calls_used"],
                                    "latency_s": r["latency_s"],
                                }
                            )
                            if sname != "no_memory":
                                ret_end = min(s1 - dt.timedelta(milliseconds=50), s0 + dt.timedelta(milliseconds=20))
                                if ret_end <= s0:
                                    ret_end = s0 + dt.timedelta(milliseconds=5)
                                t_ret = tracing.Tool(
                                    name="retrieve_memory_context",
                                    tool_call_id=f"ret_{sname}_{r['index']}",
                                    arguments=json.dumps({"system": sname, "max_chars": 30000, "task_index": r["index"]}),
                                    result=json.dumps({"injected_prompt_chars": r["prompt_chars"]}),
                                    started_at=s0,
                                    ended_at=ret_end,
                                )
                                with t_ret:
                                    pass
                            out_parts = []
                            if r.get("reasoning_excerpt"):
                                out_parts.append(tracing.ReasoningPart(content=r["reasoning_excerpt"]))
                            out_parts.append(
                                tracing.TextPart(content=r.get("raw_model_output") or json.dumps({"final_answer": pred_tag}))
                            )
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
                if chunk_idx == 0:
                    emitted_conversations.append(
                        {
                            "role": f"finer_{sname}_b00",
                            "conversation_id": conv_id,
                            "trace_id": first_trace,
                            "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                        }
                    )

        # 3. Emit FiNER Voting Policies (`fewshot_stop3_else5` and `fewshot_parallel5`) — first 2 blocks (40 tasks each)
        voting_data = json.loads((STATE_DIR / "finer_test" / "voting__FiNER.json").read_text(encoding="utf-8"))
        for pol, vlabel in [("fewshot_stop3_else5", "adaptive-stop3-else5"), ("fewshot_parallel5", "parallel-vote-5")]:
            rows = voting_data[pol]["rows"]
            for chunk_idx in (0, 20):
                chunk = rows[chunk_idx : chunk_idx + 20]
                conv_id = f"mh-finer-20261215-{pol}-b{chunk_idx//20:02d}"
                conv_name = f"FiNER XBRL · {vlabel} · tasks {chunk_idx:02d}–{chunk_idx+19:02d}"
                with tracing.Conversation(
                    conversation_id=conv_id,
                    conversation_name=conv_name,
                    attributes={
                        "study": "meta-harness-forge-20261215",
                        "dataset": "FiNER",
                        "arm": pol,
                        "agent_version": vlabel,
                        "early_stops_in_block": sum(r["early_stop"] for r in chunk),
                    },
                ):
                    first_trace = None
                    for r in chunk:
                        s0 = parse_iso_utc(r.get("started_utc"))
                        s1 = parse_iso_utc(r.get("ended_utc"), s0 + dt.timedelta(seconds=max(0.8, r["latency_s"])))
                        if s1 <= s0:
                            s1 = s0 + dt.timedelta(milliseconds=800)
                        q_preview = (r.get("raw_question") or "")[:900]
                        pred_tag = r.get("predicted_answer") or ""
                        true_tag = r.get("target_answer") or ""
                        turn = tracing.Turn(
                            agent_name="finer-xbrl-classifier",
                            agent_version=vlabel,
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
                            if first_trace is None:
                                first_trace = tid
                            turn.set_attributes(
                                {
                                    "task_index": r["index"],
                                    "arm": pol,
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
                            t_tally = tracing.Tool(
                                name="tally_plurality_vote",
                                tool_call_id=f"vote_{pol}_{r['index']}",
                                arguments=json.dumps(
                                    {
                                        "policy": pol,
                                        "candidate_tags": [s["predicted_answer"] for s in r["samples"]],
                                    }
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
                            )
                            with t_tally:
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
                if chunk_idx == 0:
                    emitted_conversations.append(
                        {
                            "role": f"finer_{pol}_b00",
                            "conversation_id": conv_id,
                            "trace_id": first_trace,
                            "url": f"https://forge.coreweave.com/agent-lens/{ENTITY}/{PUBLIC_PROJECT}/conversations/{conv_id}",
                        }
                    )
    finally:
        client.shutdown()

    return {"conversations": emitted_conversations}


def emit_wandb_runs_evaltables_and_workspace(api_key: str, search_summary: dict[str, Any]) -> dict[str, Any]:
    os.environ["WANDB_API_KEY"] = api_key
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from wandb_workspaces import expr

    eng = json.loads((CODEX_OUT / "engineering-results.json").read_text(encoding="utf-8"))
    adap = json.loads((CODEX_WORK / "adaptive-results" / "summary.json").read_text(encoding="utf-8"))
    selected_name = search_summary["validation_search"]["selected_candidate"]["system"]
    mce_arms = search_summary["mce_412_test"]["arms"]
    finer_arms = search_summary["finer_100_untouched_transfer"]["arms"]

    # Load FiNER per-row outputs for side-by-side Weave EvalTables
    finer_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for sname in ("no_memory", "fewshot_all", selected_name):
        finer_rows_by_arm[sname] = json.loads(
            (STATE_DIR / "finer_test" / f"{sname}__FiNER.json").read_text(encoding="utf-8")
        )["rows"]
    voting_finer = json.loads((STATE_DIR / "finer_test" / "voting__FiNER.json").read_text(encoding="utf-8"))
    finer_rows_by_arm["fewshot_stop3_else5"] = voting_finer["fewshot_stop3_else5"]["rows"]
    finer_rows_by_arm["fewshot_parallel5"] = voting_finer["fewshot_parallel5"]["rows"]

    arm_specs = [
        {
            "run_id": "mh20261215-01-direct-0shot",
            "display_name": "1 · Zero-shot direct (1 call)",
            "arm_key": "no_memory",
            "family": "Baseline context",
            "mce_accuracy_pct": round(mce_arms["no_memory"]["macro_accuracy_percent"], 2),
            "finer_accuracy_pct": finer_arms["no_memory"]["accuracy_percent"],
            "mce_calls_per_task": 1.0,
            "finer_calls_per_task": 1.0,
            "mce_pass_cost_usd": round(mce_arms["no_memory"]["total_cost_usd"], 4),
            "finer_pass_cost_usd": round(finer_arms["no_memory"]["cost_usd"], 4),
            "adaptive_p50_latency_s": None,
            "adaptive_p95_latency_s": None,
            "finer_p50_latency_s": finer_arms["no_memory"]["latency_p50_s"],
        },
        {
            "run_id": "mh20261215-02-fewshot-5",
            "display_name": "2 · 5-example context (1 call)",
            "arm_key": None,
            "family": "Baseline context",
            "mce_accuracy_pct": round(eng["context_means_percent"]["context_5"], 2),
            "finer_accuracy_pct": None,
            "mce_calls_per_task": 1.0,
            "finer_calls_per_task": None,
            "mce_pass_cost_usd": 0.0669,
            "finer_pass_cost_usd": None,
            "adaptive_p50_latency_s": None,
            "adaptive_p95_latency_s": None,
            "finer_p50_latency_s": None,
        },
        {
            "run_id": "mh20261215-03-fewshot-30k",
            "display_name": "3 · 30k-char example pool (1 call)",
            "arm_key": "fewshot_all",
            "family": "Baseline context",
            "mce_accuracy_pct": round(mce_arms["fewshot_all"]["macro_accuracy_percent"], 2),
            "finer_accuracy_pct": finer_arms["fewshot_all"]["accuracy_percent"],
            "mce_calls_per_task": 1.0,
            "finer_calls_per_task": 1.0,
            "mce_pass_cost_usd": round(mce_arms["fewshot_all"]["total_cost_usd"], 4),
            "finer_pass_cost_usd": round(finer_arms["fewshot_all"]["cost_usd"], 4),
            "adaptive_p50_latency_s": None,
            "adaptive_p95_latency_s": None,
            "finer_p50_latency_s": finer_arms["fewshot_all"]["latency_p50_s"],
        },
        {
            "run_id": "mh20261215-04-adaptive-3then2",
            "display_name": "4 · Adaptive vote: 3 then 2 if split",
            "arm_key": "fewshot_stop3_else5",
            "family": "Inference-time voting",
            "mce_accuracy_pct": round(adap["by_temperature"]["0"]["policies"]["stop3_else5"]["macro_accuracy"] * 100.0, 2),
            "finer_accuracy_pct": finer_arms["fewshot_stop3_else5"]["accuracy_percent"],
            "mce_calls_per_task": round(adap["by_temperature"]["0"]["policies"]["stop3_else5"]["mean_calls"], 2),
            "finer_calls_per_task": round(finer_arms["fewshot_stop3_else5"]["calls_per_task"], 2),
            "mce_pass_cost_usd": round(adap["by_temperature"]["0"]["policies"]["stop3_else5"]["usage_priced_usd"] / 2.0, 4),
            "finer_pass_cost_usd": round(finer_arms["fewshot_stop3_else5"]["cost_usd"], 4),
            "adaptive_p50_latency_s": round(adap["by_temperature"]["0"]["policies"]["stop3_else5"]["latency_p50_s"], 2),
            "adaptive_p95_latency_s": round(adap["by_temperature"]["0"]["policies"]["stop3_else5"]["latency_p95_s"], 2),
            "finer_p50_latency_s": finer_arms["fewshot_stop3_else5"]["latency_p50_s"],
        },
        {
            "run_id": "mh20261215-05-parallel-vote5",
            "display_name": "5 · Parallel 5-answer vote (5 calls)",
            "arm_key": "fewshot_parallel5",
            "family": "Inference-time voting",
            "mce_accuracy_pct": round(adap["by_temperature"]["0"]["policies"]["parallel5"]["macro_accuracy"] * 100.0, 2),
            "finer_accuracy_pct": finer_arms["fewshot_parallel5"]["accuracy_percent"],
            "mce_calls_per_task": 5.0,
            "finer_calls_per_task": 5.0,
            "mce_pass_cost_usd": round(adap["by_temperature"]["0"]["policies"]["parallel5"]["usage_priced_usd"] / 2.0, 4),
            "finer_pass_cost_usd": round(finer_arms["fewshot_parallel5"]["cost_usd"], 4),
            "adaptive_p50_latency_s": round(adap["by_temperature"]["0"]["policies"]["parallel5"]["latency_p50_s"], 2),
            "adaptive_p95_latency_s": round(adap["by_temperature"]["0"]["policies"]["parallel5"]["latency_p95_s"], 2),
            "finer_p50_latency_s": finer_arms["fewshot_parallel5"]["latency_p50_s"],
        },
        {
            "run_id": "mh20261215-06-meta-harness-winner",
            "display_name": f"6 · Meta-Harness ({selected_name}, 1 call)",
            "arm_key": selected_name,
            "family": "Agent-evolved harness",
            "mce_accuracy_pct": round(mce_arms[selected_name]["macro_accuracy_percent"], 2),
            "finer_accuracy_pct": finer_arms[selected_name]["accuracy_percent"],
            "mce_calls_per_task": 1.0,
            "finer_calls_per_task": 1.0,
            "mce_pass_cost_usd": round(mce_arms[selected_name]["total_cost_usd"], 4),
            "finer_pass_cost_usd": round(finer_arms[selected_name]["cost_usd"], 4),
            "adaptive_p50_latency_s": None,
            "adaptive_p95_latency_s": None,
            "finer_p50_latency_s": finer_arms[selected_name]["latency_p50_s"],
        },
    ]

    api = wandb.Api(timeout=60)
    run_urls: dict[str, str] = {}
    columns = [
        "task_id",
        "sec_filing_excerpt",
        "ground_truth_xbrl_tag",
        "predicted_xbrl_tag",
        "correct",
        "calls_used",
        "prompt_chars",
        "latency_s",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for spec in ([] if "--workspace-only" in sys.argv else arm_specs):
            cfg = {
                "snapshot_id": SNAPSHOT_ID,
                "arm": spec["display_name"],
                "family": spec["family"],
                "solver_model": "openai/gpt-oss-120b",
                "proposer_model": "zai-org/GLM-5.3" if spec["family"] == "Agent-evolved harness" else "none",
            }
            metrics = {k: v for k, v in spec.items() if k not in {"run_id", "display_name", "arm_key", "family"} and v is not None}
            with wandb.init(
                entity=ENTITY,
                project=PUBLIC_PROJECT,
                id=spec["run_id"],
                name=spec["display_name"],
                group=SNAPSHOT_ID,
                job_type="harness-comparison",
                config=cfg,
                dir=tmpdir,
                resume="allow",
                settings=wandb.Settings(_disable_stats=True, _disable_meta=True, disable_git=True, disable_code=True, console="off"),
            ) as run:
                run.log(metrics, step=1)
                if spec["arm_key"] and spec["arm_key"] in finer_rows_by_arm:
                    arm_rows = finer_rows_by_arm[spec["arm_key"]]
                    et_data = [
                        [
                            int(r["index"]),
                            (r.get("raw_question") or "")[:360],
                            r.get("target_answer") or "",
                            r.get("predicted_answer") or "",
                            bool(r["correct"]),
                            int(r["calls_used"]),
                            int(r["prompt_chars"]),
                            round(float(r["latency_s"]), 2),
                        ]
                        for r in arm_rows
                    ]
                    et = wandb.EvalTable(
                        columns=columns,
                        input_columns=["task_id", "sec_filing_excerpt", "ground_truth_xbrl_tag"],
                        score_columns=["correct", "calls_used", "latency_s"],
                        data=et_data,
                    )
                    run.log({"finer_xbrl_eval": et})
                run_urls[spec["run_id"]] = forge_url(run.url)
            api.run(f"{ENTITY}/{PUBLIC_PROJECT}/{spec['run_id']}").summary.update(metrics)

        # Log validation search trajectory run (`Iter 0`..`Iter 2` across all 8 systems)
        traj_id = "mh20261215-search-trajectory"
        if "--workspace-only" not in sys.argv:
            with wandb.init(
                entity=ENTITY,
                project=PUBLIC_PROJECT,
                id=traj_id,
                name="Meta-Harness Validation Search (8 candidates)",
                group="search-trajectory",
                job_type="validation-search",
                config={"snapshot_id": "mh-search-traj-20261215", "val_tasks": 130},
                dir=tmpdir,
                resume="allow",
                settings=wandb.Settings(_disable_stats=True, _disable_meta=True, disable_git=True, disable_code=True, console="off"),
            ) as tr_run:
                t_cols = ["candidate_idx", "iteration", "system", "axis", "val_macro_pct", "mean_prompt_chars", "hypothesis"]
                t_rows = []
                for idx, er in enumerate(search_summary["validation_search"]["evolution_rows"]):
                    tr_run.log(
                        {
                            "candidate_idx": idx,
                            "iteration": er["iteration"],
                            "val_macro_pct": er["val_macro_percent"],
                            "mean_prompt_chars": er["mean_prompt_chars"],
                        },
                        step=idx,
                    )
                    t_rows.append(
                        [
                            idx,
                            er["iteration"],
                            er["system"],
                            er["axis"],
                            er["val_macro_percent"],
                            er["mean_prompt_chars"],
                            er["hypothesis"][:200],
                        ]
                    )
                tr_run.log({"validation_leaderboard": wandb.Table(columns=t_cols, data=t_rows)})
                run_urls[traj_id] = forge_url(tr_run.url)

    # Create curated Workspace (`?nw=...`) and native PanelGrid for the Report
    cfg_filter = [expr.Config("snapshot_id") == SNAPSHOT_ID]
    panels = [
        wr.BarPlot(
            title="MCE 412-task macro accuracy (%)",
            metrics=["mce_accuracy_pct"],
            max_runs_to_show=10,
            max_bars_to_show=10,
            layout=wr.Layout(x=0, y=0, w=12, h=8),
        ),
        wr.BarPlot(
            title="Untouched FiNER 100-task transfer accuracy (%)",
            metrics=["finer_accuracy_pct"],
            max_runs_to_show=10,
            max_bars_to_show=10,
            layout=wr.Layout(x=12, y=0, w=12, h=8),
        ),
        wr.BarPlot(
            title="Mean solver calls per task (MCE 412)",
            metrics=["mce_calls_per_task"],
            max_runs_to_show=10,
            max_bars_to_show=10,
            layout=wr.Layout(x=0, y=8, w=12, h=8),
        ),
        wr.BarPlot(
            title="Adaptive vs parallel voting latency — p50 & p95 (seconds)",
            metrics=["adaptive_p50_latency_s", "adaptive_p95_latency_s"],
            max_runs_to_show=10,
            max_bars_to_show=10,
            layout=wr.Layout(x=12, y=8, w=12, h=8),
        ),
    ]

    workspace = ws.Workspace(
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        name="Meta-Harness Controls and Agent Search",
        sections=[
            ws.Section(
                name="Context budget, adaptive voting, and validation-selected Meta-Harness transfer",
                panels=panels,
                is_open=True,
                layout_settings=ws.SectionLayoutSettings(columns=2, rows=2),
            )
        ],
        runset_settings=ws.RunsetSettings(filters=cfg_filter),
    )
    workspace.save()
    workspace_url = forge_url(workspace.url)

    # Extract serializable PanelGrid block model for `report-panels.json`
    runset = wr.Runset(
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        name="Controls, Adaptive Voting & Meta-Harness Search",
        filters=cfg_filter,
    )
    dummy_rep = wr.Report(
        entity=ENTITY,
        project=PUBLIC_PROJECT,
        title="Panel extractor",
        blocks=[wr.PanelGrid(runsets=[runset], panels=panels)],
    )
    spec_dump = dummy_rep._to_model().spec.model_dump(by_alias=True, exclude_none=True)
    panel_grid_blocks = [b for b in spec_dump["blocks"] if b.get("type") == "panel-grid"]
    (RESULTS_DIR / "report_panel_grid.json").write_text(
        json.dumps(panel_grid_blocks, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "workspace_url": workspace_url,
        "run_urls": run_urls,
        "panel_grid_saved": str(RESULTS_DIR / "report_panel_grid.json"),
    }


def main() -> int:
    skip_lens = "--skip-lens" in sys.argv
    api_key = load_api_key()
    search_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    print("1. Ensuring public USER_READ access on wandb/meta-harness-forge-controls...", flush=True)
    proj = ensure_public_project(api_key)
    print("   Project:", proj, flush=True)

    if skip_lens:
        print("2. Skipping Agent Lens trace emission (--skip-lens; already emitted)...", flush=True)
        lens_info = {"skipped": True}
    else:
        print("2. Emitting CoreWeave Agent Lens conversations & spans...", flush=True)
        lens_info = emit_agent_lens_traces(api_key, search_summary)
        print(f"   Emitted {len(lens_info['conversations'])} key Agent Lens conversation groups.", flush=True)

    print("3. Logging W&B runs, side-by-side Weave EvalTables, and curated Forge Workspace...", flush=True)
    wb_info = emit_wandb_runs_evaltables_and_workspace(api_key, search_summary)
    print("   Workspace URL:", wb_info["workspace_url"], flush=True)

    export_manifest = {
        "project": f"{ENTITY}/{PUBLIC_PROJECT}",
        "project_info": proj,
        "agent_lens": lens_info,
        "wandb": wb_info,
    }
    out_path = RESULTS_DIR / "public_forge_export.json"
    out_path.write_text(json.dumps(export_manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved export manifest ->", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
