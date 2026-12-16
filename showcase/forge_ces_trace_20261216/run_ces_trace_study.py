#!/usr/bin/env python3
"""Controlled Meta-Harness study with live CoreWeave Evaluations (CES EvalTables)
row-level failure inspection + Agent Lens validation span telemetry.

Compares against the scorecard-only Meta-Harness search (`mh-forge-search-20261215`)
under identical solver, proposer, 2x3 budget, 30k-char memory limit, and AST gates,
plus unified canonical-wrapper controls (`fewshot_5`, `stop3_else5`, `parallel5`).
"""
from __future__ import annotations

import ast
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_ROOT = REPO_ROOT / "reference_examples"
REF_VENV_SITE = REF_ROOT / "text_classification" / ".venv" / "lib" / "python3.13" / "site-packages"
if REF_VENV_SITE.exists() and str(REF_VENV_SITE) not in sys.path:
    sys.path.append(str(REF_VENV_SITE))
sys.path.insert(0, str(REF_ROOT))

from text_classification.agents.fewshot_all import FewShotAll  # noqa: E402
from text_classification.agents.fewshot_memory import FewShotMemory  # noqa: E402
from text_classification.agents.no_memory import NoMemory  # noqa: E402
from text_classification.data.evaluators import (  # noqa: E402
    eval_finer,
    eval_lawbench,
    eval_symptom2disease,
    eval_uspto,
)
from text_classification.data.loaders import load_mce_dataset  # noqa: E402
from text_classification.llm import LLMCallable, parse_harmony_response  # noqa: E402
from text_classification.memory_system import (  # noqa: E402
    MemorySystem,
    extract_json_field,
)

HERE = Path(__file__).resolve().parent
PREV_DIR = REPO_ROOT / "showcase" / "forge_search_20261215"
CONTRACT_PATH = HERE / "research_contract.json"
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
CANDIDATES_DIR = STATE_DIR / "candidates"
PUBLIC_CANDIDATES_DIR = HERE / "candidates"

FORGE_BASE_URL = "https://api.inference.wandb.ai/v1/chat/completions"
WANDB_BASE_URL = "https://api.forge.coreweave.com"
CES_BASE_URL = "https://evaluations.wandb.ai"
PRIVATE_ENTITY = "wandb"
PRIVATE_PROJECT = "mh-forge-preflight-20261110"

SOLVER_MODEL = "openai/gpt-oss-120b"
PROPOSER_MODEL = "zai-org/GLM-5.3"
OPENAI_PROJECT = f"{PRIVATE_ENTITY}/{PRIVATE_PROJECT}"

SOLVER_INPUT_USD_PER_M = 0.03
SOLVER_OUTPUT_USD_PER_M = 0.17
PROPOSER_INPUT_USD_PER_M = 0.60
PROPOSER_OUTPUT_USD_PER_M = 2.20

MCE_DATASETS = ("USPTO", "Symptom2Disease", "LawBench")
ANON_DATASET_MAP = {
    "USPTO": "Dataset_1",
    "Symptom2Disease": "Dataset_2",
    "LawBench": "Dataset_3",
}
FORBIDDEN_TERMS = (
    "uspto",
    "smiles",
    "reactant",
    "retrosynthesis",
    "symptom2disease",
    "symptom_diagnosis",
    "diagnosis",
    "disease",
    "lawbench",
    "crime_prediction",
    "罪名",
    "finer",
    "xbrl",
    "gaap",
    "edgar",
)


class FewShot5(FewShotMemory):
    """Canonical 5-demonstration baseline under identical FewShotMemory prompt wrapper."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm, max_examples=5)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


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


def scrub_forbidden_terms(text: str) -> str:
    out = text or ""
    for term in FORBIDDEN_TERMS:
        out = re.sub(re.escape(term), "[term]", out, flags=re.IGNORECASE)
    return out


def score_prediction(dataset: str, prediction_json_or_raw: str, target: str) -> dict[str, Any]:
    wrapped = json.dumps({"final_answer": prediction_json_or_raw}, ensure_ascii=False)
    if dataset == "USPTO":
        res = eval_uspto(wrapped, target)
        return {"correct": bool(res["correct"]), "detail": res}
    if dataset == "Symptom2Disease":
        ok = bool(eval_symptom2disease(wrapped, target))
        return {"correct": ok, "detail": {"correct": ok}}
    if dataset == "LawBench":
        res = eval_lawbench(wrapped, target)
        return {"correct": bool(res["correct"]), "detail": res}
    if dataset == "FiNER":
        ok = bool(eval_finer(wrapped, target))
        return {"correct": ok, "detail": {"correct": ok}}
    raise ValueError(f"Unknown dataset: {dataset}")


def normalize_vote_label(dataset: str, answer_str: str) -> str:
    text = (answer_str or "").strip()
    if not text:
        return ""
    if dataset == "FiNER":
        return text.lower().strip()
    if dataset == "USPTO":
        parts = sorted({p.strip().lower() for p in text.split(".") if p.strip()})
        return ".".join(parts)
    if dataset == "Symptom2Disease":
        v = re.sub(r"\s+", " ", text.lower().strip())
        return re.sub(r"[.!?]+$", "", v)
    if dataset == "LawBench":
        for sep in [";", "；", ",", "，", "、"]:
            if sep in text:
                parts = sorted({p.strip() for p in text.split(sep) if p.strip()})
                return ";".join(parts)
        return text
    return text.lower().strip()


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


class ForgeGateway:
    def __init__(self, api_key: str, ledger_path: Path):
        self._key = api_key
        self._ledger_path = ledger_path
        self._lock = threading.Lock()
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def _record_attempt(self, row: dict[str, Any]) -> None:
        with self._lock:
            with self._ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        call_tag: str = "",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        payload = json.dumps(body).encode("utf-8")
        backoffs = [2.5, 5.0, 10.0, 16.0, 24.0, 35.0]
        last_err = None
        for attempt_idx in range(len(backoffs) + 1):
            started_utc = utc_now()
            t0 = time.perf_counter()
            req = urllib.request.Request(
                FORGE_BASE_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    "OpenAI-Project": OPENAI_PROJECT,
                    "User-Agent": "mhforge-ces-trace-20261216/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=240) as resp:
                    raw_bytes = resp.read()
                elapsed = time.perf_counter() - t0
                ended_utc = utc_now()
                data = json.loads(raw_bytes.decode("utf-8"))
                usage = data.get("usage") or {}
                in_tok = usage.get("prompt_tokens")
                out_tok = usage.get("completion_tokens")
                cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                reas_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if model == SOLVER_MODEL:
                    in_rate, out_rate = SOLVER_INPUT_USD_PER_M, SOLVER_OUTPUT_USD_PER_M
                else:
                    in_rate, out_rate = PROPOSER_INPUT_USD_PER_M, PROPOSER_OUTPUT_USD_PER_M

                if in_tok is not None and out_tok is not None:
                    cost_usd = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
                    unknown_usd = 0.0
                else:
                    cost_usd = 0.0
                    est_in = sum(len(json.dumps(m)) for m in messages) // 3
                    unknown_usd = (est_in * in_rate + max_tokens * out_rate) / 1_000_000.0

                attempt_rec = {
                    "call_tag": call_tag,
                    "attempt": attempt_idx + 1,
                    "status": "complete",
                    "model": model,
                    "response_model": data.get("model"),
                    "response_id": data.get("id"),
                    "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
                    "started_utc": started_utc,
                    "ended_utc": ended_utc,
                    "latency_s": round(elapsed, 6),
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "cached_tokens": cached_tok,
                    "reasoning_tokens": reas_tok,
                    "cost_usd": round(cost_usd, 8),
                    "unknown_upper_usd": round(unknown_usd, 8),
                }
                self._record_attempt(attempt_rec)
                return {"response": data, "attempt_record": attempt_rec}
            except Exception as exc:  # noqa: BLE001
                elapsed = time.perf_counter() - t0
                ended_utc = utc_now()
                code = getattr(exc, "code", None)
                err_body = ""
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:300]
                    except Exception:  # noqa: BLE001
                        err_body = ""
                is_4xx_reject = isinstance(code, int) and 400 <= code < 500 and code != 429
                is_rate_limit = code == 429
                est_in = sum(len(json.dumps(m)) for m in messages) // 3
                in_rate = SOLVER_INPUT_USD_PER_M if model == SOLVER_MODEL else PROPOSER_INPUT_USD_PER_M
                out_rate = SOLVER_OUTPUT_USD_PER_M if model == SOLVER_MODEL else PROPOSER_OUTPUT_USD_PER_M
                unknown_usd = (
                    0.0
                    if (is_4xx_reject or is_rate_limit)
                    else (est_in * in_rate + max_tokens * out_rate) / 1_000_000.0
                )
                self._record_attempt(
                    {
                        "call_tag": call_tag,
                        "attempt": attempt_idx + 1,
                        "status": (
                            "rejected"
                            if is_4xx_reject
                            else ("rate_limited" if is_rate_limit else "bounded_unknown")
                        ),
                        "http_code": code,
                        "error": f"{type(exc).__name__}: {exc} {err_body}".strip()[:300],
                        "model": model,
                        "started_utc": started_utc,
                        "ended_utc": ended_utc,
                        "latency_s": round(elapsed, 6),
                        "cost_usd": 0.0,
                        "unknown_upper_usd": round(unknown_usd, 8),
                    }
                )
                last_err = exc
                if attempt_idx < len(backoffs) and not is_4xx_reject:
                    jitter = ((hash(call_tag) & 0xFF) / 255.0) * 1.75
                    time.sleep(backoffs[attempt_idx] + jitter)
                    continue
                break
        raise RuntimeError(f"Forge chat failed for {call_tag}: {last_err}")


def make_solver_callable(gateway: ForgeGateway, call_prefix: str, trace_sink: list[dict[str, Any]]):
    call_counter = {"n": 0}
    lock = threading.Lock()

    def _call(prompt: str) -> str:
        with lock:
            call_counter["n"] += 1
            idx = call_counter["n"]
        messages = [
            {"role": "system", "content": "Reasoning: medium"},
            {"role": "user", "content": prompt},
        ]
        res = gateway.chat(
            model=SOLVER_MODEL,
            messages=messages,
            temperature=0.0,
            max_tokens=16384,
            call_tag=f"{call_prefix}.c{idx}",
        )
        choice = (res["response"].get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
        parsed = parse_harmony_response(raw_content) if raw_content else ""
        with lock:
            trace_sink.append(
                {
                    "prompt_len": len(prompt),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                    "raw_content": raw_content,
                    "parsed_content": parsed,
                    "reasoning_excerpt": (reasoning_content or "")[:600],
                    "attempt_record": res["attempt_record"],
                }
            )
        return parsed

    return _call


def load_candidate_class(name: str, code: str) -> type[MemorySystem]:
    low = code.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            raise ValueError(f"Forbidden dataset-specific term '{term}' found in candidate '{name}'")

    tree = ast.parse(code, filename=f"{name}.py")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif node.module:
                mods = [node.module.split(".")[0]]
            allowed_roots = {
                "__future__",
                "abc",
                "bisect",
                "collections",
                "copy",
                "dataclasses",
                "difflib",
                "functools",
                "hashlib",
                "heapq",
                "itertools",
                "json",
                "math",
                "operator",
                "random",
                "re",
                "statistics",
                "string",
                "threading",
                "typing",
                "unicodedata",
                "text_classification",
            }
            for m in mods:
                if node.level and node.level > 0:
                    continue
                if m and m not in allowed_roots:
                    raise ValueError(f"Disallowed import '{m}' in candidate '{name}' (use Python stdlib only)")

    rewritten = re.sub(
        r"from\s+\.\.memory_system\s+import\s+",
        "from text_classification.memory_system import ",
        code,
    )
    rewritten = re.sub(
        r"from\s+\.\.llm\s+import\s+",
        "from text_classification.llm import ",
        rewritten,
    )
    rewritten = re.sub(
        r"from\s+\.\.agents\.([a-zA-Z0-9_]+)\s+import\s+",
        r"from text_classification.agents.\1 import ",
        rewritten,
    )
    ns: dict[str, Any] = {"__name__": f"dynamic_agents.{name}"}
    exec(compile(rewritten, f"{name}.py", "exec"), ns)  # noqa: S102
    subclasses = [
        obj
        for obj in ns.values()
        if isinstance(obj, type) and issubclass(obj, MemorySystem) and obj is not MemorySystem
    ]
    if not subclasses:
        raise ValueError(f"No MemorySystem subclass defined in {name}.py")
    return subclasses[-1]


def verify_and_prototype_candidate(
    name: str,
    code: str,
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    cls = load_candidate_class(name, code)
    stats_by_anon: dict[str, Any] = {}

    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        call_count = {"learn": 0, "predict": 0}
        prompt_lengths: list[int] = []
        phase = {"mode": "learn"}

        def mock_llm(prompt: str) -> str:
            if phase["mode"] == "learn":
                call_count["learn"] += 1
                raise RuntimeError("LLM calls inside learn_from_batch are forbidden by research contract")
            call_count["predict"] += 1
            prompt_lengths.append(len(prompt))
            if len(prompt) > 36500:
                raise RuntimeError(
                    f"Prompt length {len(prompt)} exceeds contract ceiling (30,000 injected context chars + task prompt)"
                )
            sample_target = train_by_ds[ds][0]["target"]
            return json.dumps({"reasoning": "step-by-step check", "final_answer": sample_target})

        mem = cls(mock_llm)
        phase["mode"] = "predict"
        ans0, _ = mem.predict(val_by_ds[ds][0]["input"])
        if call_count["predict"] != 1:
            raise RuntimeError(f"Cold-start predict() made {call_count['predict']} LLM calls (expected 1)")

        phase["mode"] = "learn"
        batch = [
            {
                "input": ex["input"],
                "raw_question": ex.get("raw_question", ex["input"]),
                "prediction": "",
                "ground_truth": ex["target"],
                "was_correct": False,
                "metadata": {},
            }
            for ex in train_by_ds[ds]
        ]
        mem.learn_from_batch(batch)
        state_str = mem.get_state()
        if not isinstance(state_str, str):
            raise RuntimeError("get_state() must return a JSON-serializable str")

        mem2 = cls(mock_llm)
        mem2.set_state(state_str)
        ctx_len = mem2.get_context_length()
        if ctx_len > 30000:
            raise RuntimeError(f"get_context_length() returned {ctx_len} > 30,000 MAX_CHARS")

        phase["mode"] = "predict"
        prompt_lengths.clear()
        for j in range(min(5, len(val_by_ds[ds]))):
            before = call_count["predict"]
            pred, _ = mem2.predict(val_by_ds[ds][j]["input"])
            used = call_count["predict"] - before
            if used != 1:
                raise RuntimeError(f"predict() made {used} LLM calls on item {j} (expected exactly 1)")
            if not isinstance(pred, str):
                raise RuntimeError("predict() first return value must be str")

        stats_by_anon[anon] = {
            "train_loaded": len(batch),
            "reported_context_chars": ctx_len,
            "mean_total_prompt_chars_on_5_val_items": round(statistics.mean(prompt_lengths), 1),
            "max_total_prompt_chars_on_5_val_items": max(prompt_lengths),
        }

    return {
        "valid": True,
        "class_name": cls.__name__,
        "prototype_stats": stats_by_anon,
    }


def evaluate_system_split(
    *,
    system_name: str,
    cls: type[MemorySystem],
    dataset: str,
    train_examples: list[dict[str, Any]],
    eval_examples: list[dict[str, Any]],
    split_name: str,
    gateway: ForgeGateway,
    cache_path: Path,
    concurrency: int = 12,
    keep_text: bool = False,
) -> dict[str, Any]:
    existing: dict[str, Any] | None = None
    if cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))
        bad_indices = [
            i
            for i, r in enumerate(existing.get("rows") or [])
            if "Forge chat failed" in (r.get("error") or "")
        ]
        if not bad_indices:
            return existing
        print(
            f"  [repair] {split_name} | {system_name} | {dataset}: re-evaluating {len(bad_indices)} gateway-429 rows",
            flush=True,
        )

    def forbid_learn_llm(_prompt: str) -> str:
        raise RuntimeError("LLM call forbidden during learn_from_batch")

    learner = cls(forbid_learn_llm)
    batch = [
        {
            "input": ex["input"],
            "raw_question": ex.get("raw_question", ex["input"]),
            "prediction": "",
            "ground_truth": ex["target"],
            "was_correct": False,
            "metadata": {},
        }
        for ex in train_examples
    ]
    learner.learn_from_batch(batch)
    frozen_state = learner.get_state()

    rows: list[dict[str, Any] | None] = (
        list(existing["rows"]) if existing is not None else [None] * len(eval_examples)
    )
    indices_to_run = (
        [i for i, r in enumerate(rows) if r is None or "Forge chat failed" in (r.get("error") or "")]
        if existing is not None
        else list(range(len(eval_examples)))
    )

    def _run_one(idx: int, ex: dict[str, Any]) -> dict[str, Any]:
        traces: list[dict[str, Any]] = []
        llm_fn = make_solver_callable(gateway, f"{split_name}.{system_name}.{dataset}.i{idx:03d}", traces)
        worker_mem = cls(llm_fn)
        worker_mem.set_state(frozen_state)
        t0 = time.perf_counter()
        try:
            answer, _meta = worker_mem.predict(ex["input"])
            err_msg = None
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, RuntimeError) and "Forge chat failed" in str(exc):
                raise
            answer = ""
            err_msg = f"{type(exc).__name__}: {exc}"[:240]
        wall_s = time.perf_counter() - t0
        pinfo = worker_mem.get_last_prompt_info()
        graded = score_prediction(dataset, answer, ex["target"])
        norm_label = normalize_vote_label(dataset, answer)
        norm_target = normalize_vote_label(dataset, ex["target"])
        att = traces[-1]["attempt_record"] if traces else {}
        base_prompt_len = len(ex["input"])
        total_prompt_chars = int(pinfo.get("prompt_len") or (traces[-1]["prompt_len"] if traces else 0))
        injected_chars = max(0, total_prompt_chars - base_prompt_len)

        rec: dict[str, Any] = {
            "index": idx,
            "dataset": dataset,
            "system": system_name,
            "split": split_name,
            "correct": int(graded["correct"]),
            "score_detail": graded["detail"],
            "empty_answer": int(not bool(answer.strip())),
            "calls_used": len(traces),
            "prompt_chars": total_prompt_chars,
            "injected_chars": injected_chars,
            "latency_s": round(wall_s, 6),
            "cost_usd": round(sum(t["attempt_record"].get("cost_usd", 0.0) for t in traces), 8),
            "unknown_upper_usd": round(sum(t["attempt_record"].get("unknown_upper_usd", 0.0) for t in traces), 8),
            "prompt_tokens": att.get("prompt_tokens") or 0,
            "completion_tokens": att.get("completion_tokens") or 0,
            "reasoning_tokens": att.get("reasoning_tokens") or 0,
            "finish_reason": att.get("finish_reason") or "",
            "started_utc": att.get("started_utc") or "",
            "ended_utc": att.get("ended_utc") or "",
            "response_id": att.get("response_id") or "",
            "error": err_msg,
            "_pred_norm_sha": hashlib.sha256(norm_label.encode("utf-8")).hexdigest()[:12],
            "_target_norm_sha": hashlib.sha256(norm_target.encode("utf-8")).hexdigest()[:12],
            "_in_train_vocab": int(
                norm_label in {normalize_vote_label(dataset, t["target"]) for t in train_examples}
            ),
        }
        if keep_text:
            rec["raw_question"] = ex.get("raw_question", "")
            rec["predicted_answer"] = answer
            rec["target_answer"] = ex["target"]
            rec["raw_model_output"] = (traces[-1]["parsed_content"] if traces else "")[:2000]
            rec["reasoning_excerpt"] = (traces[-1]["reasoning_excerpt"] if traces else "")[:600]
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(_run_one, i, eval_examples[i]): i for i in indices_to_run}
        for fut in concurrent.futures.as_completed(futs):
            rows[futs[fut]] = fut.result()

    clean_rows = [r for r in rows if r is not None]
    acc = sum(r["correct"] for r in clean_rows) / len(clean_rows)
    out = {
        "system": system_name,
        "dataset": dataset,
        "split": split_name,
        "n": len(clean_rows),
        "correct": sum(r["correct"] for r in clean_rows),
        "accuracy": acc,
        "mean_prompt_chars": round(statistics.mean(r["prompt_chars"] for r in clean_rows), 1),
        "mean_injected_chars": round(statistics.mean(r["injected_chars"] for r in clean_rows), 1),
        "total_cost_usd": round(sum(r["cost_usd"] for r in clean_rows), 6),
        "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in clean_rows), 6),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in clean_rows), 4),
        "p95_latency_s": round(percentile([r["latency_s"] for r in clean_rows], 0.95), 4),
        "rows": clean_rows,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cache_path)
    print(
        f"  [{split_name}] {system_name:28s} | {dataset:16s} | "
        f"{out['correct']:3d}/{out['n']:3d} ({acc*100:5.2f}%) | "
        f"chars={out['mean_prompt_chars']:7.0f} (inj={out['mean_injected_chars']:6.0f}) | ${out['total_cost_usd']:.4f}",
        flush=True,
    )
    return out


def log_validation_ces_evaltable(
    *,
    api_key: str,
    system_name: str,
    val_eval_by_ds: dict[str, dict[str, Any]],
    ces_meta_cache_path: Path,
) -> dict[str, Any]:
    """Write 130 validation rows to CoreWeave Evaluations (`wandb.EvalTable(..., backend='ces')`)
    in private project `wandb/mh-forge-preflight-20261110` and return CES metadata for live queries.
    """
    if ces_meta_cache_path.exists():
        return json.loads(ces_meta_cache_path.read_text(encoding="utf-8"))

    import wandb
    from wandb.apis.public.service_api import ServiceApi

    os.environ["WANDB_DISABLE_WEAVE"] = "true"
    settings = wandb.Settings(
        api_key=api_key,
        base_url=WANDB_BASE_URL,
        disable_git=True,
        save_code=False,
        console="off",
    )
    slug = re.sub(r"[^a-z0-9]+", "-", system_name.lower()).strip("-")[:32]
    sh = hashlib.sha1(system_name.encode("utf-8")).hexdigest()[:6]
    run_id = f"mh-ces-val-{slug}-{sh}"
    columns = [
        "case_id",
        "anon_dataset",
        "question_excerpt",
        "gold_label",
        "predicted_label",
        "prompt_chars",
        "injected_chars",
        "latency_s",
        "exact_match",
        "partial_score",
    ]
    data_rows: list[list[Any]] = []
    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        for r in val_eval_by_ds[ds]["rows"]:
            q_exc = scrub_forbidden_terms((r.get("raw_question") or "")[:240])
            gold_s = scrub_forbidden_terms(str(r.get("target_answer") or ""))
            pred_s = scrub_forbidden_terms(str(r.get("predicted_answer") or ""))
            detail = r.get("score_detail") or {}
            partial = float(
                detail.get("f1", detail.get("jaccard_similarity", float(r["correct"])))
            )
            data_rows.append(
                [
                    f"{anon}_{r['index']:03d}",
                    anon,
                    q_exc,
                    gold_s,
                    pred_s,
                    int(r["prompt_chars"]),
                    int(r.get("injected_chars", 0)),
                    round(float(r["latency_s"]), 4),
                    int(r["correct"]),
                    round(partial, 4),
                ]
            )

    with tempfile.TemporaryDirectory() as td:
        run = wandb.init(
            entity=PRIVATE_ENTITY,
            project=PRIVATE_PROJECT,
            id=run_id,
            name=f"val-ces-{system_name}",
            job_type="ces_val_eval",
            dir=td,
            resume="allow",
            settings=settings,
        )
        et = wandb.EvalTable(
            columns=columns,
            data=data_rows,
            input_columns=["case_id", "anon_dataset", "question_excerpt", "gold_label"],
            output_columns=["predicted_label", "prompt_chars", "injected_chars", "latency_s"],
            score_columns=["exact_match", "partial_score"],
            backend="ces",
            unsupported_media_mode="raise",
        )
        run.log({"mce_val_eval": et})
        write_res = et._immutable_write_result
        run_url = run.url
        run.finish()

    if write_res is None:
        raise RuntimeError(f"CES EvalTable write produced no WriteResult for {system_name}")

    s_api = ServiceApi(settings)
    proj_resp = s_api.execute_graphql(
        "query P($e:String!,$p:String!){project(entityName:$e,name:$p){internalId}}",
        variables={"e": PRIVATE_ENTITY, "p": PRIVATE_PROJECT},
    )
    scope_id = proj_resp["project"]["internalId"]

    meta = {
        "system": system_name,
        "run_id": run_id,
        "run_url": run_url,
        "scope_id": scope_id,
        "history_value": dict(write_res.history_value),
    }
    ces_meta_cache_path.parent.mkdir(parents=True, exist_ok=True)
    ces_meta_cache_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [CES val] logged {system_name} -> evaluation_version_id={meta['history_value']['evaluation_version_id']}",
        flush=True,
    )
    return meta


def fetch_ces_version_rows_by_case(api_key: str, scope_id: str, evaluation_version_id: str) -> dict[str, dict[str, Any]]:
    """Read back rows directly from CoreWeave Evaluations (`coreweave_evaluations.Client`)."""
    import coreweave_evaluations

    with coreweave_evaluations.Client(base_url=CES_BASE_URL, api_key=api_key) as client:
        scorer_names: dict[tuple[str, str], str] = {}
        by_case: dict[str, dict[str, Any]] = {}
        cursor: str | None = None
        while True:
            page = client.eval_tables.versions.rows.list(
                evaluation_version_id,
                namespace="wandb",
                scope_id=scope_id,
                limit=200,
                cursor=cursor if cursor else coreweave_evaluations.omit,
            )
            for row in page.rows:
                inp = dict(row.input or {})
                out = dict(row.output or {})
                scores_named: dict[str, Any] = {}
                for sc in row.scores or []:
                    key = (sc.scorer_id, sc.scorer_version_id)
                    if key not in scorer_names:
                        sv = client.scorers.versions.get(
                            sc.scorer_version_id,
                            scorer_id=sc.scorer_id,
                            namespace="wandb",
                            scope_id=scope_id,
                        )
                        scorer_names[key] = sv.name
                    scores_named[scorer_names[key]] = sc.value
                cid = str(inp.get("case_id", ""))
                by_case[cid] = {
                    "input": inp,
                    "output": out,
                    "scores": scores_named,
                }
            if not page.next_cursor:
                break
            cursor = page.next_cursor
    return by_case


def build_ces_eval_diff_report(
    *,
    api_key: str,
    candidate_meta: dict[str, Any],
    reference_meta: dict[str, Any],
    max_cases_per_dataset: int = 4,
) -> dict[str, Any]:
    """Compare two validation runs row-by-row via live CoreWeave Evaluations (`CES`) readback."""
    scope_id = candidate_meta["scope_id"]
    cand_rows = fetch_ces_version_rows_by_case(
        api_key, scope_id, candidate_meta["history_value"]["evaluation_version_id"]
    )
    ref_rows = fetch_ces_version_rows_by_case(
        api_key, scope_id, reference_meta["history_value"]["evaluation_version_id"]
    )

    by_anon: dict[str, Any] = {}
    cand_accs: list[float] = []
    ref_accs: list[float] = []

    for anon in ("Dataset_1", "Dataset_2", "Dataset_3"):
        cids = sorted(cid for cid in cand_rows if cid.startswith(f"{anon}_"))
        wins, losses, both_ok, both_bad = [], [], [], []
        cand_inj, ref_inj = [], []
        for cid in cids:
            cr = cand_rows[cid]
            rr = ref_rows[cid]
            cok = int(cr["scores"].get("exact_match", 0))
            rok = int(rr["scores"].get("exact_match", 0))
            cand_inj.append(int(cr["output"].get("injected_chars", 0)))
            ref_inj.append(int(rr["output"].get("injected_chars", 0)))
            rec = {
                "case_id": cid,
                "question_excerpt": cr["input"].get("question_excerpt", ""),
                "gold_label": cr["input"].get("gold_label", ""),
                "candidate_prediction": cr["output"].get("predicted_label", ""),
                "reference_prediction": rr["output"].get("predicted_label", ""),
                "candidate_exact_match": cok,
                "reference_exact_match": rok,
                "candidate_partial_score": cr["scores"].get("partial_score", 0.0),
                "reference_partial_score": rr["scores"].get("partial_score", 0.0),
                "candidate_injected_chars": int(cr["output"].get("injected_chars", 0)),
                "reference_injected_chars": int(rr["output"].get("injected_chars", 0)),
            }
            if cok == 1 and rok == 0:
                wins.append(rec)
            elif cok == 0 and rok == 1:
                losses.append(rec)
            elif cok == 1 and rok == 1:
                both_ok.append(rec)
            else:
                both_bad.append(rec)

        n = max(1, len(cids))
        c_acc = (len(wins) + len(both_ok)) / n * 100.0
        r_acc = (len(losses) + len(both_ok)) / n * 100.0
        cand_accs.append(c_acc)
        ref_accs.append(r_acc)

        sample_failures = (losses + both_bad)[:max_cases_per_dataset]
        sample_wins = wins[:2]
        by_anon[anon] = {
            "n_val": len(cids),
            "candidate_accuracy_percent": round(c_acc, 2),
            "reference_accuracy_percent": round(r_acc, 2),
            "delta_vs_reference_pp": round(c_acc - r_acc, 2),
            "paired_counts": {
                "wins_vs_reference": len(wins),
                "regressions_vs_reference": len(losses),
                "both_correct": len(both_ok),
                "both_wrong": len(both_bad),
            },
            "memory_budget_utilization": {
                "candidate_mean_injected_chars": round(statistics.mean(cand_inj), 1) if cand_inj else 0.0,
                "reference_mean_injected_chars": round(statistics.mean(ref_inj), 1) if ref_inj else 0.0,
                "max_allowed_injected_chars": 30000,
                "candidate_pct_of_30k_budget": round((statistics.mean(cand_inj) / 30000.0) * 100.0, 1) if cand_inj else 0.0,
            },
            "sample_regressions_and_errors": sample_failures,
            "sample_wins_over_reference": sample_wins,
        }

    return {
        "source": "CoreWeave Evaluations (CES eval-table-ces row readback)",
        "candidate_system": candidate_meta["system"],
        "candidate_evaluation_version_id": candidate_meta["history_value"]["evaluation_version_id"],
        "reference_system": reference_meta["system"],
        "reference_evaluation_version_id": reference_meta["history_value"]["evaluation_version_id"],
        "candidate_macro_val_percent": round(statistics.mean(cand_accs), 2),
        "reference_macro_val_percent": round(statistics.mean(ref_accs), 2),
        "macro_delta_pp": round(statistics.mean(cand_accs) - statistics.mean(ref_accs), 2),
        "datasets": by_anon,
    }


def build_agent_lens_span_telemetry(
    system_name: str,
    val_eval_by_ds: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Summarize solver validation spans (script profile, label pool topology, budget & token spans)."""
    by_ds: dict[str, Any] = {}
    accs: list[float] = []
    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        ev = val_eval_by_ds[ds]
        rows = ev["rows"]
        accs.append(ev["accuracy"])

        # Character script profile from raw validation questions
        all_q = "".join(r.get("raw_question", "") for r in rows)
        n_ch = max(1, len(all_q))
        ascii_alnum = sum(1 for c in all_q if c.isascii() and c.isalnum())
        non_ascii = sum(1 for c in all_q if not c.isascii())
        punct_sym = sum(1 for c in all_q if c.isascii() and not c.isalnum() and not c.isspace())

        # Training label topology (purely structural, domain-agnostic)
        label_counts: dict[str, int] = {}
        multi_delim_targets = 0
        for t in train_by_ds[ds]:
            nt = normalize_vote_label(ds, t["target"])
            label_counts[nt] = label_counts.get(nt, 0) + 1
            if any(sep in str(t["target"]) for sep in [".", ";", "；", "、"]):
                multi_delim_targets += 1
        counts_list = sorted(label_counts.values())
        singleton_share = sum(1 for c in counts_list if c == 1) / max(1, len(counts_list))

        wrong = [r for r in rows if not r["correct"]]
        inj_list = [float(r.get("injected_chars", 0)) for r in rows]
        pchars = [float(r["prompt_chars"]) for r in rows]
        lats = [float(r["latency_s"]) for r in rows]

        by_ds[anon] = {
            "n_train_available": len(train_by_ds[ds]),
            "n_val_spans": len(rows),
            "val_accuracy_percent": round(ev["accuracy"] * 100.0, 2),
            "input_script_profile": {
                "ascii_alnum_pct": round(ascii_alnum / n_ch * 100.0, 1),
                "non_ascii_unicode_pct": round(non_ascii / n_ch * 100.0, 1),
                "ascii_punct_symbol_pct": round(punct_sym / n_ch * 100.0, 1),
            },
            "train_label_topology": {
                "unique_normalized_targets": len(label_counts),
                "median_examples_per_target": round(statistics.median(counts_list), 1) if counts_list else 0.0,
                "singleton_target_pct": round(singleton_share * 100.0, 1),
                "delimited_multi_part_target_pct": round(multi_delim_targets / max(1, len(train_by_ds[ds])) * 100.0, 1),
            },
            "solver_span_metrics": {
                "injected_memory_chars_p10_p50_p90": [
                    round(percentile(inj_list, 0.10), 0),
                    round(percentile(inj_list, 0.50), 0),
                    round(percentile(inj_list, 0.90), 0),
                ],
                "total_prompt_chars_mean": round(statistics.mean(pchars), 1),
                "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rows), 1),
                "reasoning_tokens_mean": round(statistics.mean(r["reasoning_tokens"] for r in rows), 1),
                "latency_p50_p95_s": [round(percentile(lats, 0.50), 2), round(percentile(lats, 0.95), 2)],
                "empty_or_json_parse_errors": sum(r["empty_answer"] for r in rows),
                "length_truncations": sum(1 for r in rows if r.get("finish_reason") == "length"),
                "wrong_predictions_outside_train_targets": sum(1 - r["_in_train_vocab"] for r in wrong),
            },
        }

    return {
        "source": "CoreWeave Agent Lens validation span telemetry",
        "system": system_name,
        "equal_dataset_macro_val_percent": round(statistics.mean(accs) * 100.0, 2),
        "datasets": by_ds,
    }


PROPOSER_SYSTEM_PROMPT = """You are the autonomous Meta-Harness Proposer Agent evolving Python `MemorySystem` harnesses.
Follow every constraint strictly:
1. First call `read_search_state`, `inspect_agent_lens_spans`, and `inspect_ces_eval_diff` on existing systems (especially `fewshot_all` and top prior candidates) to examine REAL row-level validation failures, character-script profiles (ASCII vs non-ASCII/CJK vs punctuation-dense strings), label-pool sparsity (dense closed sets vs sparse/singleton 100+ label pools), and 30,000-character memory budget utilization.
2. Design EXACTLY 3 genuinely distinct `MemorySystem` mechanisms for this iteration (never parameter-only constant tweaks!).
   - Ground your mechanisms in what the CES EvalTable row diffs and Agent Lens span telemetry show:
     * Tokenization & similarity must work across BOTH Latin/symbol-heavy strings AND unspaced non-ASCII/Unicode scripts (e.g., hybrid character n-grams + Unicode word/symbol tokens rather than ASCII-only `[a-z0-9]+` regexes).
     * Context budget utilization: if a strategy groups by label or selects top matches, watch `injected_memory_chars`! On sparse or large-label pools (or unseen 100+ label tasks), rigid small-k caps leave most of the 30,000-character budget unused—ensure high-similarity retrieved examples fill up toward `MAX_CHARS = 30000` (with most-similar placed closest to the query if helpful) rather than starving context!
     * Output preservation: never corrupt valid delimiter characters (like `.` or `;`) in `final_answer`!
3. HARD CONSTRAINTS enforced by `prototype_candidate`:
   - Subclass `MemorySystem` (`from text_classification.memory_system import MemorySystem, extract_json_field` and `from text_classification.llm import LLMCallable`).
   - ZERO LLM calls in `learn_from_batch` (pure Python indexing/statistics/TF-IDF over `batch_results`, stdlib only — no sklearn/numpy).
   - EXACTLY 1 LLM call in `predict(self, input: str)` via `self.call_llm(prompt)` and extract answer via `extract_json_field(response, "final_answer")`.
   - `get_context_length()` and injected memory context MUST stay <= 30,000 characters (`MAX_CHARS = 30000`).
   - `get_state()` / `set_state(state)` MUST serialize/restore all learned index/state cleanly as JSON strings!
   - NEVER mention dataset-specific terms (chemistry, medical, legal, financial, etc.) in code, comments, or prompt strings. Keep every heuristic 100% domain-agnostic!
   - Preserve cold-start safety (`predict` works when `learn_from_batch` has not been called).
4. Prototype ONE candidate per turn (keep each module concise, <= 135 lines of clean stdlib Python) via `prototype_candidate` and fix any validation error until all 3 return `valid: true`.
5. Finally call `submit_iteration_candidates` with your 3 validated candidate names."""


def run_proposer_iteration(
    *,
    iteration: int,
    api_key: str,
    gateway: ForgeGateway,
    frontier_summary: dict[str, Any],
    evolution_rows: list[dict[str, Any]],
    ces_meta_lookup: dict[str, dict[str, Any]],
    span_telemetry_lookup: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
    session_cache_path: Path,
) -> dict[str, Any]:
    if session_cache_path.exists():
        return json.loads(session_cache_path.read_text(encoding="utf-8"))

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    baseline_code = (REF_ROOT / "text_classification" / "agents" / "fewshot_memory.py").read_text(encoding="utf-8")
    validated_store: dict[str, dict[str, Any]] = {}
    submitted: list[dict[str, Any]] = []
    span_events: list[dict[str, Any]] = []
    diff_cache: dict[tuple[str, str], dict[str, Any]] = {}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_search_state",
                "description": "Read current validation frontier, past evolution_summary rows, and reference FewShotMemory implementation.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_ces_eval_diff",
                "description": "Query CoreWeave Evaluations (CES EvalTable) validation rows to inspect paired wins/regressions, memory budget utilization, and concrete failure rows for `system_name` vs `reference_system` across Dataset_1..3.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "system_name": {"type": "string"},
                        "reference_system": {"type": "string", "default": "fewshot_all"},
                    },
                    "required": ["system_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_agent_lens_spans",
                "description": "Inspect Agent Lens validation span telemetry (character script profile, label-pool sparsity/topology, injected memory char percentiles, token usage, parse/truncation counts) for `system_name`.",
                "parameters": {
                    "type": "object",
                    "properties": {"system_name": {"type": "string"}},
                    "required": ["system_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "prototype_candidate",
                "description": "Validate and dry-run a proposed MemorySystem Python module against all AST, single-call, 30k-char cap, serialization, and domain-agnostic gates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "snake_case module name"},
                        "axis": {"type": "string", "description": "exploitation or exploration"},
                        "hypothesis": {"type": "string", "description": "Falsifiable 1-sentence mechanism hypothesis"},
                        "code": {"type": "string", "description": "Complete Python source defining a MemorySystem subclass"},
                    },
                    "required": ["name", "axis", "hypothesis", "code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_iteration_candidates",
                "description": "Finalize the 3 prototyped candidate names for outer-loop validation benchmarking.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_names": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 3,
                            "maxItems": 3,
                        }
                    },
                    "required": ["candidate_names"],
                },
            },
        },
    ]

    existing_names = sorted(list(ces_meta_lookup.keys()))
    user_prompt = (
        f"Run Iteration {iteration} of Meta-Harness memory-system evolution with CES EvalTable + Agent Lens observability.\n"
        f"Evaluated systems available for `inspect_ces_eval_diff` and `inspect_agent_lens_spans`: {existing_names}.\n"
        f"Already used candidate names (do not reuse): {[r['system'] for r in evolution_rows]}.\n"
        "First inspect Agent Lens span telemetry and CES EvalTable row diffs (especially comparing candidates against `fewshot_all`), "
        "then prototype 3 distinct, domain-agnostic mechanisms until all 3 pass `prototype_candidate`, and call `submit_iteration_candidates`."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PROPOSER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    session_started = utc_now()
    for step in range(24):
        res = gateway.chat(
            model=PROPOSER_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=32768,
            reasoning_effort="low",
            tools=tools,
            call_tag=f"ces_proposer.iter{iteration}.s{step+1}",
        )
        choice = (res["response"].get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        assistant_content = msg.get("content") or ""
        reasoning_text = msg.get("reasoning_content") or msg.get("reasoning") or ""

        span_events.append(
            {
                "type": "llm",
                "step": step + 1,
                "assistant_content": assistant_content[:3000],
                "reasoning_excerpt": reasoning_text[:1500],
                "tool_call_names": [tc.get("function", {}).get("name") for tc in tool_calls],
                "attempt_record": res["attempt_record"],
            }
        )

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        if not tool_calls:
            if len(submitted) == 3:
                break
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"You have validated {list(validated_store.keys())} so far and have not completed "
                        "`submit_iteration_candidates` with 3 valid candidates. Continue using tools now."
                    ),
                }
            )
            continue

        for tc in tool_calls:
            t_start = utc_now()
            fn_name = tc.get("function", {}).get("name", "")
            raw_args = tc.get("function", {}).get("arguments") or "{}"
            tc_id = tc.get("id") or f"call_{step}_{fn_name}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as exc:  # noqa: BLE001
                args = {}
                tool_out = {"error": f"Invalid JSON arguments: {exc}"}
            else:
                try:
                    if fn_name == "read_search_state":
                        tool_out = {
                            "iteration": iteration,
                            "frontier_val": frontier_summary,
                            "evolution_summary": evolution_rows,
                            "reference_fewshot_memory_py": baseline_code,
                        }
                    elif fn_name == "inspect_ces_eval_diff":
                        sname = str(args.get("system_name", ""))
                        rname = str(args.get("reference_system", "fewshot_all") or "fewshot_all")
                        if sname not in ces_meta_lookup or rname not in ces_meta_lookup:
                            tool_out = {
                                "error": f"Unknown system ({sname!r} or {rname!r}). Available: {sorted(ces_meta_lookup.keys())}"
                            }
                        else:
                            ckey = (sname, rname)
                            if ckey not in diff_cache:
                                diff_cache[ckey] = build_ces_eval_diff_report(
                                    api_key=api_key,
                                    candidate_meta=ces_meta_lookup[sname],
                                    reference_meta=ces_meta_lookup[rname],
                                )
                            tool_out = diff_cache[ckey]
                    elif fn_name == "inspect_agent_lens_spans":
                        sname = str(args.get("system_name", ""))
                        if sname not in span_telemetry_lookup:
                            tool_out = {
                                "error": f"Unknown system {sname!r}. Available: {sorted(span_telemetry_lookup.keys())}"
                            }
                        else:
                            tool_out = span_telemetry_lookup[sname]
                    elif fn_name == "prototype_candidate":
                        cname = re.sub(r"[^a-z0-9_]", "_", str(args.get("name", "")).lower()).strip("_")
                        reserved = {
                            "no_memory",
                            "fewshot_all",
                            "fewshot_memory",
                            "fewshot_5",
                            "bm25_similar_last",
                            "label_inventory_contract",
                            "stratified_contrastive",
                            "char_ngram_tfidf_recency",
                            "label_signature_cooccurrence",
                            "structural_contract_memory",
                        }
                        if not cname or cname in reserved or cname in ces_meta_lookup:
                            raise ValueError(f"Candidate name '{cname}' is empty or already exists")
                        code = str(args.get("code", ""))
                        check = verify_and_prototype_candidate(cname, code, train_by_ds, val_by_ds)
                        cand_file = CANDIDATES_DIR / f"{cname}.py"
                        cand_file.write_text(code, encoding="utf-8")
                        (PUBLIC_CANDIDATES_DIR / f"{cname}.py").write_text(code, encoding="utf-8")
                        validated_store[cname] = {
                            "name": cname,
                            "axis": str(args.get("axis", "exploitation")),
                            "hypothesis": str(args.get("hypothesis", "")),
                            "class_name": check["class_name"],
                            "prototype_stats": check["prototype_stats"],
                            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                            "file": f"candidates/{cname}.py",
                        }
                        tool_out = {
                            "valid": True,
                            "name": cname,
                            "prototype_stats": check["prototype_stats"],
                            "validated_count": len(validated_store),
                        }
                    elif fn_name == "submit_iteration_candidates":
                        names = [str(x).lower().strip() for x in (args.get("candidate_names") or [])]
                        missing = [n for n in names if n not in validated_store]
                        if len(set(names)) != 3 or missing:
                            raise ValueError(
                                f"Need 3 distinct candidates that passed prototype_candidate. Missing: {missing}; validated={list(validated_store.keys())}"
                            )
                        submitted = [validated_store[n] for n in names]
                        tool_out = {"submitted": names, "status": "ok"}
                    else:
                        tool_out = {"error": f"Unknown tool '{fn_name}'"}
                except Exception as exc:  # noqa: BLE001
                    tool_out = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}

            t_end = utc_now()
            tool_str = json.dumps(tool_out, ensure_ascii=False)
            # Redact raw MCE question/label excerpts in saved span_events preview so public trace export stays MCE-redacted
            safe_preview_obj = tool_out
            if fn_name == "inspect_ces_eval_diff" and isinstance(tool_out, dict) and "datasets" in tool_out:
                safe_ds = {}
                for anon_k, dv in tool_out["datasets"].items():
                    safe_ds[anon_k] = {
                        k: v
                        for k, v in dv.items()
                        if k not in ("sample_regressions_and_errors", "sample_wins_over_reference")
                    }
                    safe_ds[anon_k]["inspected_failure_rows"] = len(dv.get("sample_regressions_and_errors", []))
                safe_preview_obj = {**tool_out, "datasets": safe_ds}
            span_events.append(
                {
                    "type": "tool",
                    "step": step + 1,
                    "tool_name": fn_name,
                    "tool_call_id": tc_id,
                    "arguments_preview": raw_args[:2000],
                    "result_preview": json.dumps(safe_preview_obj, ensure_ascii=False)[:2500],
                    "started_utc": t_start,
                    "ended_utc": t_end,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_str,
                }
            )

        if len(submitted) == 3:
            break

    if len(submitted) < 3:
        if len(validated_store) >= 3:
            submitted = list(validated_store.values())[:3]
        else:
            raise RuntimeError(
                f"Proposer iteration {iteration} ended with only {len(validated_store)} valid candidates"
            )

    session_ended = utc_now()
    out = {
        "iteration": iteration,
        "started_utc": session_started,
        "ended_utc": session_ended,
        "user_prompt": user_prompt,
        "submitted_candidates": submitted,
        "span_events": span_events,
    }
    session_cache_path.parent.mkdir(parents=True, exist_ok=True)
    session_cache_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [CES+Trace proposer iter {iteration}] submitted: {[c['name'] for c in submitted]}", flush=True)
    return out


def run_split_voting_policies(
    *,
    dataset: str,
    train_examples: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
    gateway: ForgeGateway,
    cache_path: Path,
    concurrency: int = 24,
) -> dict[str, Any]:
    """Run live `parallel5` and `stop3_else5` voting policies over canonical `FewShotAll` prompts."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    def forbid_learn(_p: str) -> str:
        raise RuntimeError("No LLM in learn_from_batch")

    base_mem = FewShotAll(forbid_learn)
    base_mem.learn_from_batch(
        [
            {
                "input": ex["input"],
                "raw_question": ex.get("raw_question", ex["input"]),
                "prediction": "",
                "ground_truth": ex["target"],
                "was_correct": False,
                "metadata": {},
            }
            for ex in train_examples
        ]
    )
    frozen_state = base_mem.get_state()

    prompts: list[str] = []
    for ex in test_examples:
        captured: list[str] = []

        def _cap(p: str) -> str:
            captured.append(p)
            return '{"reasoning":"ok","final_answer":""}'

        m = FewShotAll(_cap)
        m.set_state(frozen_state)
        m.predict(ex["input"])
        prompts.append(captured[0])

    def _single_draw(policy: str, idx: int, sample_pos: int, prompt: str) -> dict[str, Any]:
        traces: list[dict[str, Any]] = []
        fn = make_solver_callable(gateway, f"mce_vote.{dataset}.{policy}.i{idx:03d}.s{sample_pos}", traces)
        resp_text = fn(prompt)
        ans = extract_json_field(resp_text, "final_answer")
        norm = normalize_vote_label(dataset, ans)
        tr = traces[-1]
        return {
            "sample_pos": sample_pos,
            "predicted_answer": ans,
            "norm_label": norm,
            "attempt_record": tr["attempt_record"],
        }

    def _plurality_pick(samples: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
        counts: dict[str, int] = {}
        first_pos: dict[str, int] = {}
        for s in samples:
            lbl = s["norm_label"]
            if not lbl:
                continue
            counts[lbl] = counts.get(lbl, 0) + 1
            first_pos.setdefault(lbl, s["sample_pos"])
        if not counts:
            return samples[0], 0
        best_lbl = sorted(counts.keys(), key=lambda k: (-counts[k], first_pos[k]))[0]
        for s in samples:
            if s["norm_label"] == best_lbl:
                return s, counts[best_lbl]
        return samples[0], counts[best_lbl]

    def _eval_parallel5_item(idx: int) -> dict[str, Any]:
        prompt = prompts[idx]
        ex = test_examples[idx]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as sub:
            futs = [sub.submit(_single_draw, "p5", idx, s, prompt) for s in range(5)]
            samples = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        samples.sort(key=lambda x: x["sample_pos"])
        chosen, agree = _plurality_pick(samples)
        graded = score_prediction(dataset, chosen["predicted_answer"], ex["target"])
        norm_target = normalize_vote_label(dataset, ex["target"])
        return {
            "index": idx,
            "dataset": dataset,
            "policy": "fewshot_parallel5",
            "correct": int(graded["correct"]),
            "score_detail": graded["detail"],
            "calls_used": 5,
            "early_stopped": 0,
            "agreement_count": agree,
            "prompt_chars": len(prompt),
            "latency_s": round(wall_s, 6),
            "cost_usd": round(sum(s["attempt_record"].get("cost_usd", 0.0) for s in samples), 8),
            "unknown_upper_usd": round(sum(s["attempt_record"].get("unknown_upper_usd", 0.0) for s in samples), 8),
            "prompt_tokens": sum(s["attempt_record"].get("prompt_tokens") or 0 for s in samples),
            "completion_tokens": sum(s["attempt_record"].get("completion_tokens") or 0 for s in samples),
            "_pred_norm_sha": hashlib.sha256(chosen["norm_label"].encode("utf-8")).hexdigest()[:12],
            "_target_norm_sha": hashlib.sha256(norm_target.encode("utf-8")).hexdigest()[:12],
        }

    def _eval_stop3_item(idx: int) -> dict[str, Any]:
        prompt = prompts[idx]
        ex = test_examples[idx]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as sub:
            futs3 = [sub.submit(_single_draw, "s35", idx, s, prompt) for s in range(3)]
            samples = [f.result() for f in futs3]
        samples.sort(key=lambda x: x["sample_pos"])
        non_empty = [s["norm_label"] for s in samples if s["norm_label"]]
        unanimous_3 = len(non_empty) == 3 and len(set(non_empty)) == 1
        if not unanimous_3:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as sub2:
                futs2 = [sub2.submit(_single_draw, "s35", idx, s, prompt) for s in (3, 4)]
                samples.extend(f.result() for f in futs2)
            samples.sort(key=lambda x: x["sample_pos"])
        wall_s = time.perf_counter() - t0
        chosen, agree = _plurality_pick(samples)
        graded = score_prediction(dataset, chosen["predicted_answer"], ex["target"])
        norm_target = normalize_vote_label(dataset, ex["target"])
        return {
            "index": idx,
            "dataset": dataset,
            "policy": "fewshot_stop3_else5",
            "correct": int(graded["correct"]),
            "score_detail": graded["detail"],
            "calls_used": len(samples),
            "early_stopped": int(unanimous_3),
            "agreement_count": agree,
            "prompt_chars": len(prompt),
            "latency_s": round(wall_s, 6),
            "cost_usd": round(sum(s["attempt_record"].get("cost_usd", 0.0) for s in samples), 8),
            "unknown_upper_usd": round(sum(s["attempt_record"].get("unknown_upper_usd", 0.0) for s in samples), 8),
            "prompt_tokens": sum(s["attempt_record"].get("prompt_tokens") or 0 for s in samples),
            "completion_tokens": sum(s["attempt_record"].get("completion_tokens") or 0 for s in samples),
            "_pred_norm_sha": hashlib.sha256(chosen["norm_label"].encode("utf-8")).hexdigest()[:12],
            "_target_norm_sha": hashlib.sha256(norm_target.encode("utf-8")).hexdigest()[:12],
        }

    # Keep total concurrent HTTP requests <= 30 (6*5=30 for p5, 9*3=27 for s35) to prevent 429s
    p5_rows: list[dict[str, Any] | None] = [None] * len(test_examples)
    s35_rows: list[dict[str, Any] | None] = [None] * len(test_examples)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs_p5 = {pool.submit(_eval_parallel5_item, i): i for i in range(len(test_examples))}
        for fut in concurrent.futures.as_completed(futs_p5):
            p5_rows[futs_p5[fut]] = fut.result()

    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        futs_s35 = {pool.submit(_eval_stop3_item, i): i for i in range(len(test_examples))}
        for fut in concurrent.futures.as_completed(futs_s35):
            s35_rows[futs_s35[fut]] = fut.result()

    clean_p5 = [r for r in p5_rows if r is not None]
    clean_s35 = [r for r in s35_rows if r is not None]

    def _summarize(name: str, rlist: list[dict[str, Any]]) -> dict[str, Any]:
        lats = [r["latency_s"] for r in rlist]
        return {
            "policy": name,
            "dataset": dataset,
            "n": len(rlist),
            "correct": sum(r["correct"] for r in rlist),
            "accuracy": sum(r["correct"] for r in rlist) / len(rlist),
            "calls_per_task": round(statistics.mean(r["calls_used"] for r in rlist), 4),
            "early_stops": sum(r["early_stopped"] for r in rlist),
            "early_stopped_wrong": sum(1 for r in rlist if r["early_stopped"] and not r["correct"]),
            "latency_p50_s": round(percentile(lats, 0.50), 4),
            "latency_p95_s": round(percentile(lats, 0.95), 4),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rlist), 6),
            "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in rlist), 6),
            "mean_prompt_chars": round(statistics.mean(r["prompt_chars"] for r in rlist), 1),
            "rows": rlist,
        }

    out = {
        "fewshot_parallel5": _summarize("fewshot_parallel5", clean_p5),
        "fewshot_stop3_else5": _summarize("fewshot_stop3_else5", clean_s35),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cache_path)
    print(
        f"  [mce_vote] {dataset:16s} | p5={out['fewshot_parallel5']['accuracy']*100:5.2f}% "
        f"(p95={out['fewshot_parallel5']['latency_p95_s']:.1f}s, ${out['fewshot_parallel5']['total_cost_usd']:.4f}) | "
        f"s35={out['fewshot_stop3_else5']['accuracy']*100:5.2f}% "
        f"(calls={out['fewshot_stop3_else5']['calls_per_task']:.2f}, p95={out['fewshot_stop3_else5']['latency_p95_s']:.1f}s, ${out['fewshot_stop3_else5']['total_cost_usd']:.4f})",
        flush=True,
    )
    return out


def paired_macro_bootstrap(
    arm_a_by_ds: dict[str, list[int]],
    arm_b_by_ds: dict[str, list[int]],
    draws: int = 10000,
    seed: int = 20261216,
) -> dict[str, Any]:
    rng = random.Random(seed)
    datasets = list(arm_a_by_ds.keys())
    obs_a = statistics.mean(statistics.mean(arm_a_by_ds[d]) for d in datasets) * 100.0
    obs_b = statistics.mean(statistics.mean(arm_b_by_ds[d]) for d in datasets) * 100.0
    obs_diff = obs_a - obs_b

    boot_diffs: list[float] = []
    for _ in range(draws):
        d_acc = 0.0
        for d in datasets:
            va = arm_a_by_ds[d]
            vb = arm_b_by_ds[d]
            n = len(va)
            s = 0
            for _j in range(n):
                k = rng.randrange(n)
                s += va[k] - vb[k]
            d_acc += (s / n) * 100.0
        boot_diffs.append(d_acc / len(datasets))
    boot_diffs.sort()
    lo = boot_diffs[int(0.025 * draws)]
    hi = boot_diffs[int(0.975 * draws)]

    gain = loss = both_ok = both_bad = 0
    for d in datasets:
        for a, b in zip(arm_a_by_ds[d], arm_b_by_ds[d]):
            if a == 1 and b == 0:
                gain += 1
            elif a == 0 and b == 1:
                loss += 1
            elif a == 1 and b == 1:
                both_ok += 1
            else:
                both_bad += 1
    return {
        "delta_pp": round(obs_diff, 4),
        "ci95_pp": [round(lo, 4), round(hi, 4)],
        "paired_counts": {"gain": gain, "loss": loss, "both_correct": both_ok, "both_wrong": both_bad},
    }


def main() -> None:
    api_key = load_api_key()
    gateway = ForgeGateway(api_key, STATE_DIR / "provider_attempts.jsonl")

    train_by_ds = {ds: load_mce_dataset(ds, "train") for ds in MCE_DATASETS}
    val_by_ds = {ds: load_mce_dataset(ds, "val") for ds in MCE_DATASETS}
    test_by_ds = {ds: load_mce_dataset(ds, "test") for ds in MCE_DATASETS}
    finer_train = load_mce_dataset("FiNER", "train")
    finer_test = load_mce_dataset("FiNER", "test")

    print("=== Phase 0: Validation baselines + live CES EvalTable registration ===", flush=True)
    val_results: dict[str, dict[str, dict[str, Any]]] = {}
    ces_meta_lookup: dict[str, dict[str, Any]] = {}
    span_telemetry_lookup: dict[str, dict[str, Any]] = {}
    evolution_rows: list[dict[str, Any]] = []

    baseline_specs: list[tuple[str, type[MemorySystem]]] = [
        ("no_memory", NoMemory),
        ("fewshot_5", FewShot5),
        ("fewshot_all", FewShotAll),
    ]
    for bname, bcls in baseline_specs:
        val_results[bname] = {}
        for ds in MCE_DATASETS:
            val_results[bname][ds] = evaluate_system_split(
                system_name=bname,
                cls=bcls,
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=val_by_ds[ds],
                split_name="val",
                gateway=gateway,
                cache_path=STATE_DIR / "val" / f"{bname}__{ds}.json",
                keep_text=True,
            )
        ces_meta_lookup[bname] = log_validation_ces_evaltable(
            api_key=api_key,
            system_name=bname,
            val_eval_by_ds=val_results[bname],
            ces_meta_cache_path=STATE_DIR / "ces_val" / f"{bname}.json",
        )
        span_telemetry_lookup[bname] = build_agent_lens_span_telemetry(bname, val_results[bname], train_by_ds)
        macro_v = statistics.mean(val_results[bname][ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
        evolution_rows.append(
            {
                "iteration": 0,
                "system": bname,
                "axis": "baseline",
                "hypothesis": "Canonical reference baseline",
                "val_macro_percent": round(macro_v, 2),
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(val_results[bname][ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "mean_prompt_chars": round(
                    statistics.mean(val_results[bname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                ),
            }
        )

    def _build_frontier() -> dict[str, Any]:
        ranked = sorted(evolution_rows, key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]))
        per_ds_best = {}
        for anon in ("Dataset_1", "Dataset_2", "Dataset_3"):
            best_r = max(evolution_rows, key=lambda r: r["val_by_dataset"][anon])
            per_ds_best[anon] = {"best_system": best_r["system"], "val_percent": best_r["val_by_dataset"][anon]}
        return {"top_macro": ranked[:5], "best_by_dataset": per_ds_best}

    proposed_entries: list[dict[str, Any]] = []
    for it in (1, 2):
        print(f"\n=== Phase {it}: Proposer Iteration {it} (GLM-5.3 + CES EvalTable + Agent Lens) ===", flush=True)
        sess = run_proposer_iteration(
            iteration=it,
            api_key=api_key,
            gateway=gateway,
            frontier_summary=_build_frontier(),
            evolution_rows=evolution_rows,
            ces_meta_lookup=ces_meta_lookup,
            span_telemetry_lookup=span_telemetry_lookup,
            train_by_ds=train_by_ds,
            val_by_ds=val_by_ds,
            session_cache_path=STATE_DIR / "proposer" / f"iter_{it}.json",
        )
        for cand in sess["submitted_candidates"]:
            cname = cand["name"]
            code = (CANDIDATES_DIR / f"{cname}.py").read_text(encoding="utf-8")
            (PUBLIC_CANDIDATES_DIR / f"{cname}.py").write_text(code, encoding="utf-8")
            ccls = load_candidate_class(cname, code)
            val_results[cname] = {}
            for ds in MCE_DATASETS:
                val_results[cname][ds] = evaluate_system_split(
                    system_name=cname,
                    cls=ccls,
                    dataset=ds,
                    train_examples=train_by_ds[ds],
                    eval_examples=val_by_ds[ds],
                    split_name="val",
                    gateway=gateway,
                    cache_path=STATE_DIR / "val" / f"{cname}__{ds}.json",
                    keep_text=True,
                )
            ces_meta_lookup[cname] = log_validation_ces_evaltable(
                api_key=api_key,
                system_name=cname,
                val_eval_by_ds=val_results[cname],
                ces_meta_cache_path=STATE_DIR / "ces_val" / f"{cname}.json",
            )
            span_telemetry_lookup[cname] = build_agent_lens_span_telemetry(cname, val_results[cname], train_by_ds)
            macro_v = statistics.mean(val_results[cname][ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
            row_entry = {
                "iteration": it,
                "system": cname,
                "axis": cand["axis"],
                "hypothesis": cand["hypothesis"],
                "code_sha256": cand["code_sha256"],
                "val_macro_percent": round(macro_v, 2),
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(val_results[cname][ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "val_by_real_dataset": {
                    ds: round(val_results[cname][ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "mean_prompt_chars": round(
                    statistics.mean(val_results[cname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                ),
            }
            evolution_rows.append(row_entry)
            proposed_entries.append(row_entry)

    # Pre-committed selection rule (identical to mh-forge-search-20261215)
    selected_entry = sorted(
        proposed_entries,
        key=lambda x: (-x["val_macro_percent"], x["mean_prompt_chars"]),
    )[0]
    selected_name = selected_entry["system"]
    selected_code = (CANDIDATES_DIR / f"{selected_name}.py").read_text(encoding="utf-8")
    selected_cls = load_candidate_class(selected_name, selected_code)
    print(
        f"\n=== Pre-committed validation winner: {selected_name} ({selected_entry['val_macro_percent']:.2f}% val macro) ===",
        flush=True,
    )

    # Phase 3A: Held-out 412-task MCE Test + Canonical Controls
    print("\n=== Phase 3A: Held-out 412-task MCE Test & Unified Controls ===", flush=True)
    mce_test_evals: dict[str, dict[str, dict[str, Any]]] = {}

    # Reuse frozen canonical results for no_memory, fewshot_all, and stratified_contrastive (scorecard-only winner)
    for reuse_sys in ("no_memory", "fewshot_all", "stratified_contrastive"):
        mce_test_evals[reuse_sys] = {}
        for ds in MCE_DATASETS:
            src = PREV_DIR / "state" / "mce_test" / f"{reuse_sys}__{ds}.json"
            dst = STATE_DIR / "mce_test" / f"{reuse_sys}__{ds}.json"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            mce_test_evals[reuse_sys][ds] = json.loads(dst.read_text(encoding="utf-8"))

    # Run canonical fewshot_5 and selected CES+Trace winner on 412-task MCE test
    for sname, scls in [("fewshot_5", FewShot5), (selected_name, selected_cls)]:
        mce_test_evals[sname] = {}
        for ds in MCE_DATASETS:
            mce_test_evals[sname][ds] = evaluate_system_split(
                system_name=sname,
                cls=scls,
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=test_by_ds[ds],
                split_name="mce_test",
                gateway=gateway,
                cache_path=STATE_DIR / "mce_test" / f"{sname}__{ds}.json",
                keep_text=False,
            )

    # Phase 3B: Untouched 100-task FiNER SEC XBRL Transfer (run before 5-vote MCE sweep)
    print("\n=== Phase 3B: Untouched 100-task FiNER SEC XBRL Transfer ===", flush=True)
    finer_evals: dict[str, dict[str, Any]] = {}
    for reuse_sys in ("no_memory", "fewshot_all", "stratified_contrastive"):
        src = PREV_DIR / "state" / "finer_test" / f"{reuse_sys}__FiNER.json"
        dst = STATE_DIR / "finer_test" / f"{reuse_sys}__FiNER.json"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        finer_evals[reuse_sys] = json.loads(dst.read_text(encoding="utf-8"))

    finer_vote_src = PREV_DIR / "state" / "finer_test" / "voting__FiNER.json"
    finer_vote_dst = STATE_DIR / "finer_test" / "voting__FiNER.json"
    if not finer_vote_dst.exists():
        finer_vote_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(finer_vote_src, finer_vote_dst)
    finer_voting = json.loads(finer_vote_dst.read_text(encoding="utf-8"))

    for sname, scls in [("fewshot_5", FewShot5), (selected_name, selected_cls)]:
        finer_evals[sname] = evaluate_system_split(
            system_name=sname,
            cls=scls,
            dataset="FiNER",
            train_examples=finer_train,
            eval_examples=finer_test,
            split_name="finer_test",
            gateway=gateway,
            cache_path=STATE_DIR / "finer_test" / f"{sname}__FiNER.json",
            keep_text=True,
        )

    # Run canonical parallel5 and stop3_else5 voting over FewShotAll on 412-task MCE test
    mce_vote_by_ds: dict[str, dict[str, Any]] = {}
    for ds in MCE_DATASETS:
        mce_vote_by_ds[ds] = run_split_voting_policies(
            dataset=ds,
            train_examples=train_by_ds[ds],
            test_examples=test_by_ds[ds],
            gateway=gateway,
            cache_path=STATE_DIR / "mce_test" / f"voting__{ds}.json",
        )

    # Assemble complete summary with paired bootstrap CIs
    def _mce_single_arm_summary(sname: str) -> dict[str, Any]:
        evs = mce_test_evals[sname]
        all_lats = [r["latency_s"] for ds in MCE_DATASETS for r in evs[ds]["rows"]]
        return {
            "macro_accuracy_percent": round(statistics.mean(evs[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0, 4),
            "per_dataset_percent": {ds: round(evs[ds]["accuracy"] * 100.0, 4) for ds in MCE_DATASETS},
            "calls_per_task": 1.0,
            "total_cost_usd": round(sum(evs[ds]["total_cost_usd"] for ds in MCE_DATASETS), 6),
            "total_unknown_upper_usd": round(sum(evs[ds]["total_unknown_upper_usd"] for ds in MCE_DATASETS), 6),
            "mean_prompt_chars": round(statistics.mean(evs[ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1),
            "latency_p50_s": round(percentile(all_lats, 0.50), 4),
            "latency_p95_s": round(percentile(all_lats, 0.95), 4),
        }

    def _mce_vote_arm_summary(pol: str) -> dict[str, Any]:
        all_rows = [r for ds in MCE_DATASETS for r in mce_vote_by_ds[ds][pol]["rows"]]
        all_lats = [r["latency_s"] for r in all_rows]
        return {
            "macro_accuracy_percent": round(
                statistics.mean(mce_vote_by_ds[ds][pol]["accuracy"] for ds in MCE_DATASETS) * 100.0, 4
            ),
            "per_dataset_percent": {ds: round(mce_vote_by_ds[ds][pol]["accuracy"] * 100.0, 4) for ds in MCE_DATASETS},
            "calls_per_task": round(statistics.mean(r["calls_used"] for r in all_rows), 4),
            "early_stops": sum(r["early_stopped"] for r in all_rows),
            "early_stopped_wrong": sum(1 for r in all_rows if r["early_stopped"] and not r["correct"]),
            "total_cost_usd": round(sum(mce_vote_by_ds[ds][pol]["total_cost_usd"] for ds in MCE_DATASETS), 6),
            "total_unknown_upper_usd": round(
                sum(mce_vote_by_ds[ds][pol]["total_unknown_upper_usd"] for ds in MCE_DATASETS), 6
            ),
            "mean_prompt_chars": round(
                statistics.mean(mce_vote_by_ds[ds][pol]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
            ),
            "latency_p50_s": round(percentile(all_lats, 0.50), 4),
            "latency_p95_s": round(percentile(all_lats, 0.95), 4),
        }

    mce_vecs: dict[str, dict[str, list[int]]] = {}
    for sname in ("no_memory", "fewshot_5", "fewshot_all", "stratified_contrastive", selected_name):
        mce_vecs[sname] = {ds: [r["correct"] for r in mce_test_evals[sname][ds]["rows"]] for ds in MCE_DATASETS}
    for pol in ("fewshot_stop3_else5", "fewshot_parallel5"):
        mce_vecs[pol] = {ds: [r["correct"] for r in mce_vote_by_ds[ds][pol]["rows"]] for ds in MCE_DATASETS}

    finer_vecs: dict[str, dict[str, list[int]]] = {}
    for sname in ("no_memory", "fewshot_5", "fewshot_all", "stratified_contrastive", selected_name):
        finer_vecs[sname] = {"FiNER": [r["correct"] for r in finer_evals[sname]["rows"]]}
    finer_vecs["fewshot_stop3_else5"] = {"FiNER": [r["correct"] for r in finer_voting["fewshot_stop3_else5"]["rows"]]}
    finer_vecs["fewshot_parallel5"] = {"FiNER": [r["correct"] for r in finer_voting["fewshot_parallel5"]["rows"]]}

    def _finer_single_summary(sname: str) -> dict[str, Any]:
        ev = finer_evals[sname]
        lats = [r["latency_s"] for r in ev["rows"]]
        return {
            "accuracy_percent": round(ev["accuracy"] * 100.0, 4),
            "calls_per_task": 1.0,
            "cost_usd": ev["total_cost_usd"],
            "unknown_upper_usd": ev["total_unknown_upper_usd"],
            "latency_p50_s": round(percentile(lats, 0.50), 4),
            "latency_p95_s": round(percentile(lats, 0.95), 4),
            "mean_prompt_chars": ev["mean_prompt_chars"],
        }

    # Ledger summary
    ledger_path = STATE_DIR / "provider_attempts.jsonl"
    status_counts: dict[str, int] = {}
    solver_usd = proposer_usd = unknown_usd = 0.0
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            st = rec.get("status", "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
            if rec.get("model") == SOLVER_MODEL:
                solver_usd += float(rec.get("cost_usd", 0.0))
            else:
                proposer_usd += float(rec.get("cost_usd", 0.0))
            unknown_usd += float(rec.get("unknown_upper_usd", 0.0))

    summary = {
        "schema": "mhforge.ces-trace-results/1",
        "campaign": "mh-ces-trace-20261216",
        "contract_sha256": hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
        "completed_utc": utc_now(),
        "validation_search": {
            "tasks": {"USPTO": 30, "Symptom2Disease": 50, "LawBench": 50, "total": 130},
            "evolution_rows": evolution_rows,
            "selected_candidate": selected_entry,
            "ces_val_versions": {
                k: v["history_value"]["evaluation_version_id"] for k, v in ces_meta_lookup.items()
            },
        },
        "mce_412_test": {
            "arms": {
                "no_memory": _mce_single_arm_summary("no_memory"),
                "fewshot_5": _mce_single_arm_summary("fewshot_5"),
                "fewshot_all": _mce_single_arm_summary("fewshot_all"),
                "mh_score_only": {
                    "candidate_name": "stratified_contrastive",
                    **_mce_single_arm_summary("stratified_contrastive"),
                },
                "mh_ces_trace": {
                    "candidate_name": selected_name,
                    **_mce_single_arm_summary(selected_name),
                },
                "fewshot_stop3_else5": _mce_vote_arm_summary("fewshot_stop3_else5"),
                "fewshot_parallel5": _mce_vote_arm_summary("fewshot_parallel5"),
            },
            "comparisons": {
                "ces_trace_minus_score_only": paired_macro_bootstrap(
                    mce_vecs[selected_name], mce_vecs["stratified_contrastive"]
                ),
                "ces_trace_minus_fewshot_all": paired_macro_bootstrap(
                    mce_vecs[selected_name], mce_vecs["fewshot_all"]
                ),
                "score_only_minus_fewshot_all": paired_macro_bootstrap(
                    mce_vecs["stratified_contrastive"], mce_vecs["fewshot_all"]
                ),
                "fewshot_all_minus_fewshot_5": paired_macro_bootstrap(
                    mce_vecs["fewshot_all"], mce_vecs["fewshot_5"]
                ),
                "fewshot_5_minus_no_memory": paired_macro_bootstrap(
                    mce_vecs["fewshot_5"], mce_vecs["no_memory"]
                ),
                "parallel5_minus_fewshot_all": paired_macro_bootstrap(
                    mce_vecs["fewshot_parallel5"], mce_vecs["fewshot_all"]
                ),
                "stop3_else5_minus_parallel5": paired_macro_bootstrap(
                    mce_vecs["fewshot_stop3_else5"], mce_vecs["fewshot_parallel5"]
                ),
                "ces_trace_minus_stop3_else5": paired_macro_bootstrap(
                    mce_vecs[selected_name], mce_vecs["fewshot_stop3_else5"]
                ),
            },
        },
        "finer_100_untouched_transfer": {
            "arms": {
                "no_memory": _finer_single_summary("no_memory"),
                "fewshot_5": _finer_single_summary("fewshot_5"),
                "fewshot_all": _finer_single_summary("fewshot_all"),
                "mh_score_only": {
                    "candidate_name": "stratified_contrastive",
                    **_finer_single_summary("stratified_contrastive"),
                },
                "mh_ces_trace": {
                    "candidate_name": selected_name,
                    **_finer_single_summary(selected_name),
                },
                "fewshot_stop3_else5": {
                    "accuracy_percent": round(finer_voting["fewshot_stop3_else5"]["accuracy"] * 100.0, 4),
                    "calls_per_task": finer_voting["fewshot_stop3_else5"]["mean_calls"],
                    "early_stops": finer_voting["fewshot_stop3_else5"]["early_stops"],
                    "early_stopped_wrong": finer_voting["fewshot_stop3_else5"]["early_stopped_wrong"],
                    "cost_usd": finer_voting["fewshot_stop3_else5"]["total_cost_usd"],
                    "unknown_upper_usd": finer_voting["fewshot_stop3_else5"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_voting["fewshot_stop3_else5"]["latency_p50_s"],
                    "latency_p95_s": finer_voting["fewshot_stop3_else5"]["latency_p95_s"],
                    "mean_prompt_chars": 36905.2,
                },
                "fewshot_parallel5": {
                    "accuracy_percent": round(finer_voting["fewshot_parallel5"]["accuracy"] * 100.0, 4),
                    "calls_per_task": 5.0,
                    "cost_usd": finer_voting["fewshot_parallel5"]["total_cost_usd"],
                    "unknown_upper_usd": finer_voting["fewshot_parallel5"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_voting["fewshot_parallel5"]["latency_p50_s"],
                    "latency_p95_s": finer_voting["fewshot_parallel5"]["latency_p95_s"],
                    "mean_prompt_chars": 36905.2,
                },
            },
            "comparisons": {
                "ces_trace_minus_score_only": paired_macro_bootstrap(
                    finer_vecs[selected_name], finer_vecs["stratified_contrastive"]
                ),
                "ces_trace_minus_fewshot_all": paired_macro_bootstrap(
                    finer_vecs[selected_name], finer_vecs["fewshot_all"]
                ),
                "score_only_minus_fewshot_all": paired_macro_bootstrap(
                    finer_vecs["stratified_contrastive"], finer_vecs["fewshot_all"]
                ),
                "fewshot_all_minus_fewshot_5": paired_macro_bootstrap(
                    finer_vecs["fewshot_all"], finer_vecs["fewshot_5"]
                ),
                "fewshot_5_minus_no_memory": paired_macro_bootstrap(
                    finer_vecs["fewshot_5"], finer_vecs["no_memory"]
                ),
                "parallel5_minus_fewshot_all": paired_macro_bootstrap(
                    finer_vecs["fewshot_parallel5"], finer_vecs["fewshot_all"]
                ),
                "stop3_else5_minus_parallel5": paired_macro_bootstrap(
                    finer_vecs["fewshot_stop3_else5"], finer_vecs["fewshot_parallel5"]
                ),
            },
        },
        "ledger": {
            "attempts_by_status": status_counts,
            "solver_observed_usd": round(solver_usd, 6),
            "proposer_observed_usd": round(proposer_usd, 6),
            "total_observed_usd": round(solver_usd + proposer_usd, 6),
            "total_unknown_upper_usd": round(unknown_usd, 6),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== Study complete! Wrote {out_path} ===", flush=True)
    print(json.dumps(summary["mce_412_test"]["arms"], indent=2))
    print(json.dumps(summary["finer_100_untouched_transfer"]["arms"], indent=2))


if __name__ == "__main__":
    main()
