#!/usr/bin/env python3
"""Prospective Meta-Harness search + untouched FiNER transfer study on CoreWeave Forge.

Frozen contract: showcase/forge_search_20261215/research_contract.json
All completed stages persist atomically under showcase/forge_search_20261215/state/
so interrupted runs resume without re-issuing completed inference calls.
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
import statistics
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_ROOT = REPO_ROOT / "reference_examples"
sys.path.insert(0, str(REF_ROOT))

from text_classification.agents.fewshot_all import FewShotAll  # noqa: E402
from text_classification.agents.no_memory import NoMemory  # noqa: E402
from text_classification.data.evaluators import (  # noqa: E402
    eval_finer,
    eval_lawbench,
    eval_symptom2disease,
    eval_uspto,
    extract_final_answer,
)
from text_classification.data.loaders import load_mce_dataset  # noqa: E402
from text_classification.llm import parse_harmony_response  # noqa: E402
from text_classification.memory_system import (  # noqa: E402
    MemorySystem,
    extract_json_field,
)

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE / "research_contract.json"
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
CANDIDATES_DIR = STATE_DIR / "candidates"

FORGE_BASE_URL = "https://api.inference.wandb.ai/v1/chat/completions"
SOLVER_MODEL = "openai/gpt-oss-120b"
PROPOSER_MODEL = "zai-org/GLM-5.3"
OPENAI_PROJECT = "wandb/mh-forge-preflight-20261110"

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


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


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
        backoffs = [4.0, 12.0, 25.0]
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
                    "User-Agent": "mhforge-search-20261215/1.0",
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
                return {
                    "response": data,
                    "attempt_record": attempt_rec,
                }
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
                est_in = sum(len(json.dumps(m)) for m in messages) // 3
                in_rate = SOLVER_INPUT_USD_PER_M if model == SOLVER_MODEL else PROPOSER_INPUT_USD_PER_M
                out_rate = SOLVER_OUTPUT_USD_PER_M if model == SOLVER_MODEL else PROPOSER_OUTPUT_USD_PER_M
                unknown_usd = 0.0 if is_4xx_reject else (est_in * in_rate + max_tokens * out_rate) / 1_000_000.0
                self._record_attempt(
                    {
                        "call_tag": call_tag,
                        "attempt": attempt_idx + 1,
                        "status": "rejected" if is_4xx_reject else "bounded_unknown",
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
                    time.sleep(backoffs[attempt_idx])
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

    # Rewrite relative imports (`from ..memory_system import ...` / `from ..llm import ...`) so exec works cleanly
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
        # Cold-start check
        phase["mode"] = "predict"
        ans0, _ = mem.predict(val_by_ds[ds][0]["input"])
        if call_count["predict"] != 1:
            raise RuntimeError(f"Cold-start predict() made {call_count['predict']} LLM calls (expected 1)")

        # Learn on training batch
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
            pred, meta = mem2.predict(val_by_ds[ds][j]["input"])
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
    concurrency: int = 16,
    keep_public_text: bool = False,
) -> dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    # Train offline memory state deterministically (0 LLM calls allowed in learn_from_batch)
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

    rows: list[dict[str, Any] | None] = [None] * len(eval_examples)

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
            answer = ""
            err_msg = f"{type(exc).__name__}: {exc}"[:240]
        wall_s = time.perf_counter() - t0
        pinfo = worker_mem.get_last_prompt_info()
        graded = score_prediction(dataset, answer, ex["target"])
        norm_label = normalize_vote_label(dataset, answer)
        norm_target = normalize_vote_label(dataset, ex["target"])
        att = traces[-1]["attempt_record"] if traces else {}
        rec: dict[str, Any] = {
            "index": idx,
            "dataset": dataset,
            "system": system_name,
            "split": split_name,
            "correct": int(graded["correct"]),
            "score_detail": graded["detail"],
            "empty_answer": int(not bool(answer.strip())),
            "calls_used": len(traces),
            "prompt_chars": pinfo.get("prompt_len") or (traces[-1]["prompt_len"] if traces else 0),
            "latency_s": round(wall_s, 6),
            "cost_usd": round(sum(t["attempt_record"].get("cost_usd", 0.0) for t in traces), 8),
            "unknown_upper_usd": round(sum(t["attempt_record"].get("unknown_upper_usd", 0.0) for t in traces), 8),
            "prompt_tokens": att.get("prompt_tokens"),
            "completion_tokens": att.get("completion_tokens"),
            "reasoning_tokens": att.get("reasoning_tokens"),
            "finish_reason": att.get("finish_reason"),
            "started_utc": att.get("started_utc"),
            "ended_utc": att.get("ended_utc"),
            "response_id": att.get("response_id"),
            "error": err_msg,
            # Private diagnostic flags for anonymized val summaries (stripped before public MCE export)
            "_pred_norm_sha": hashlib.sha256(norm_label.encode("utf-8")).hexdigest()[:12],
            "_target_norm_sha": hashlib.sha256(norm_target.encode("utf-8")).hexdigest()[:12],
            "_in_train_vocab": int(
                norm_label in {normalize_vote_label(dataset, t["target"]) for t in train_examples}
            ),
        }
        if keep_public_text:
            rec["raw_question"] = ex.get("raw_question", "")
            rec["input_prompt"] = (pinfo.get("prompt_text") or ex["input"])[:4500]
            rec["predicted_answer"] = answer
            rec["target_answer"] = ex["target"]
            rec["raw_model_output"] = (traces[-1]["parsed_content"] if traces else "")[:2000]
            rec["reasoning_excerpt"] = (traces[-1]["reasoning_excerpt"] if traces else "")[:600]
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(_run_one, i, ex): i for i, ex in enumerate(eval_examples)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            rows[i] = fut.result()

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
        "total_cost_usd": round(sum(r["cost_usd"] for r in clean_rows), 6),
        "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in clean_rows), 6),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in clean_rows), 4),
        "rows": clean_rows,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cache_path)
    print(
        f"  [{split_name}] {system_name:28s} | {dataset:16s} | "
        f"{out['correct']:3d}/{out['n']:3d} ({acc*100:5.2f}%) | "
        f"chars={out['mean_prompt_chars']:7.0f} | ${out['total_cost_usd']:.4f}",
        flush=True,
    )
    return out


def build_anonymized_val_diagnostics(
    system_name: str,
    val_eval_by_ds: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    by_ds = {}
    accs = []
    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        ev = val_eval_by_ds[ds]
        rows = ev["rows"]
        accs.append(ev["accuracy"])
        wrong = [r for r in rows if not r["correct"]]
        empty_n = sum(r["empty_answer"] for r in rows)
        out_of_vocab_wrong = sum(1 - r["_in_train_vocab"] for r in wrong)
        unique_train_targets = len({normalize_vote_label(ds, t["target"]) for t in train_by_ds[ds]})
        avg_demo_chars = statistics.mean(
            len(t.get("raw_question", t["input"])) + len(t["target"]) + 8 for t in train_by_ds[ds]
        )
        est_demos_fitting_30k = min(len(train_by_ds[ds]), int(30000 // max(1.0, avg_demo_chars)))

        extra_metrics: dict[str, Any] = {}
        if ds == "USPTO":
            jacc = [r["score_detail"].get("jaccard_similarity", 0.0) for r in wrong]
            extra_metrics = {
                "output_structure": "unordered_multi_token_set_separated_by_delimiter",
                "mean_partial_set_jaccard_on_errors": round(statistics.mean(jacc), 3) if jacc else 0.0,
            }
        elif ds == "Symptom2Disease":
            extra_metrics = {
                "output_structure": f"closed_vocabulary_single_label ({unique_train_targets} distinct classes in train)",
                "wrong_predictions_outside_train_label_set": out_of_vocab_wrong,
            }
        elif ds == "LawBench":
            f1s = [r["score_detail"].get("f1", 0.0) for r in wrong]
            fps = sum(r["score_detail"].get("fp", 0) for r in wrong)
            fns = sum(r["score_detail"].get("fn", 0) for r in wrong)
            extra_metrics = {
                "output_structure": f"multi_label_set ({unique_train_targets} distinct label combinations in train)",
                "mean_partial_f1_on_errors": round(statistics.mean(f1s), 3) if f1s else 0.0,
                "false_positive_extra_labels_on_errors": fps,
                "false_negative_missed_labels_on_errors": fns,
            }

        by_ds[anon] = {
            "n_train_available": len(train_by_ds[ds]),
            "n_val": ev["n"],
            "val_accuracy_percent": round(ev["accuracy"] * 100.0, 2),
            "errors": len(wrong),
            "empty_or_json_parse_failures": empty_n,
            "mean_prompt_chars": ev["mean_prompt_chars"],
            "approx_random_demos_fitting_30k_cap": f"{est_demos_fitting_30k}/{len(train_by_ds[ds])}",
            **extra_metrics,
        }

    return {
        "system": system_name,
        "equal_dataset_macro_val_accuracy_percent": round(statistics.mean(accs) * 100.0, 2),
        "datasets": by_ds,
    }


PROPOSER_SYSTEM_PROMPT = """You are the autonomous Meta-Harness Proposer Agent evolving Python `MemorySystem` harnesses.
Follow every constraint strictly:
1. First call `read_search_state` and `inspect_val_diagnostics` on existing systems to understand failure modes across Dataset_1, Dataset_2, and Dataset_3.
2. Design EXACTLY 3 genuinely distinct `MemorySystem` mechanisms for this iteration (never parameter-only constant tweaks!).
   - Examples of genuine mechanisms: BM25 / character+word n-gram TF-IDF similarity retrieval ordering (most similar last / recency bias), compact observed label-inventory header + format exemplar rules when target space is closed/semi-closed, label-stratified diversity + hard-neighbor contrastive pairing, structural feature/length matching + JSON output contract hardening.
3. HARD CONSTRAINTS enforced by `prototype_candidate`:
   - Subclass `MemorySystem` (`from text_classification.memory_system import MemorySystem, extract_json_field` and `from text_classification.llm import LLMCallable`).
   - ZERO LLM calls in `learn_from_batch` (pure Python indexing/statistics/TF-IDF over `batch_results`, stdlib only — no sklearn/numpy).
   - EXACTLY 1 LLM call in `predict(self, input: str)` via `self.call_llm(prompt)` and extract answer via `extract_json_field(response, "final_answer")`.
   - `get_context_length()` and injected memory context MUST stay <= 30,000 characters (`MAX_CHARS = 30000`).
   - `get_state()` / `set_state(state)` MUST serialize/restore all learned index/state cleanly as JSON strings!
   - NEVER mention dataset-specific terms (chemistry, medical, legal, financial, etc.) in code, comments, or prompt strings. Keep every heuristic 100% domain-agnostic!
   - Preserve cold-start safety (`predict` works when `learn_from_batch` has not been called).
4. Prototype ONE candidate per turn (keep each module concise, <= 120 lines of clean stdlib Python) via `prototype_candidate` and fix any validation error until all 3 return `valid: true`.
5. Finally call `submit_iteration_candidates` with your 3 validated candidate names."""


def run_proposer_iteration(
    *,
    iteration: int,
    gateway: ForgeGateway,
    frontier_summary: dict[str, Any],
    evolution_rows: list[dict[str, Any]],
    diagnostics_lookup: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
    session_cache_path: Path,
) -> dict[str, Any]:
    if session_cache_path.exists():
        return json.loads(session_cache_path.read_text(encoding="utf-8"))

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    baseline_code = (REF_ROOT / "text_classification" / "agents" / "fewshot_memory.py").read_text(encoding="utf-8")
    validated_store: dict[str, dict[str, Any]] = {}
    submitted: list[dict[str, Any]] = []
    span_events: list[dict[str, Any]] = []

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
                "name": "inspect_val_diagnostics",
                "description": "Inspect anonymized validation accuracy, prompt utilization, and error-mode diagnostics across Dataset_1, Dataset_2, and Dataset_3 for an evaluated system.",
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
                        "name": {"type": "string", "description": "snake_case module name, e.g. bm25_label_guided"},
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

    existing_names = sorted(list(diagnostics_lookup.keys()))
    user_prompt = (
        f"Run Iteration {iteration} of Meta-Harness memory-system evolution.\n"
        f"Evaluated systems available for `inspect_val_diagnostics`: {existing_names}.\n"
        f"Already used candidate names (do not reuse): {[r['system'] for r in evolution_rows]}.\n"
        "Inspect the state and diagnostics, prototype 3 distinct mechanisms until all 3 pass `prototype_candidate`, "
        "and call `submit_iteration_candidates`."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PROPOSER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    session_started = utc_now()
    for step in range(22):
        res = gateway.chat(
            model=PROPOSER_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=32768,
            reasoning_effort="low",
            tools=tools,
            call_tag=f"proposer.iter{iteration}.s{step+1}",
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
                    elif fn_name == "inspect_val_diagnostics":
                        sname = str(args.get("system_name", ""))
                        if sname not in diagnostics_lookup:
                            tool_out = {
                                "error": f"Unknown system '{sname}'. Available: {sorted(diagnostics_lookup.keys())}"
                            }
                        else:
                            tool_out = diagnostics_lookup[sname]
                    elif fn_name == "prototype_candidate":
                        cname = re.sub(r"[^a-z0-9_]", "_", str(args.get("name", "")).lower()).strip("_")
                        if not cname or cname in {"no_memory", "fewshot_all", "fewshot_memory"} or cname in diagnostics_lookup:
                            raise ValueError(f"Candidate name '{cname}' is empty or already exists")
                        code = str(args.get("code", ""))
                        check = verify_and_prototype_candidate(cname, code, train_by_ds, val_by_ds)
                        cand_file = CANDIDATES_DIR / f"{cname}.py"
                        cand_file.write_text(code, encoding="utf-8")
                        validated_store[cname] = {
                            "name": cname,
                            "axis": str(args.get("axis", "exploitation")),
                            "hypothesis": str(args.get("hypothesis", "")),
                            "class_name": check["class_name"],
                            "prototype_stats": check["prototype_stats"],
                            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                            "file": str(cand_file.relative_to(HERE)),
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
                                f"Need 3 distinct candidates that passed prototype_candidate. Missing/unvalidated: {missing}; validated={list(validated_store.keys())}"
                            )
                        submitted = [validated_store[n] for n in names]
                        tool_out = {"submitted": names, "status": "ok"}
                    else:
                        tool_out = {"error": f"Unknown tool '{fn_name}'"}
                except Exception as exc:  # noqa: BLE001
                    tool_out = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}

            t_end = utc_now()
            tool_str = json.dumps(tool_out, ensure_ascii=False)
            span_events.append(
                {
                    "type": "tool",
                    "step": step + 1,
                    "tool_name": fn_name,
                    "tool_call_id": tc_id,
                    "arguments_preview": raw_args[:2500],
                    "result_preview": tool_str[:2500],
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
    print(
        f"  [proposer iter {iteration}] submitted: {[c['name'] for c in submitted]}",
        flush=True,
    )
    return out


def run_finer_voting_policies(
    *,
    train_examples: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
    gateway: ForgeGateway,
    cache_path: Path,
) -> dict[str, Any]:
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

    # Build deterministic prompts once (FewShotAll uses input-hash seeding, so prompt is identical per task)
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
        fn = make_solver_callable(gateway, f"finer_vote.{policy}.i{idx:03d}.s{sample_pos}", traces)
        resp_text = fn(prompt)
        ans = extract_json_field(resp_text, "final_answer")
        norm = normalize_vote_label("FiNER", ans)
        tr = traces[-1]
        return {
            "sample_pos": sample_pos,
            "predicted_answer": ans,
            "norm_label": norm,
            "raw_model_output": resp_text[:1500],
            "reasoning_excerpt": tr["reasoning_excerpt"],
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
            if lbl not in first_pos:
                first_pos[lbl] = s["sample_pos"]
        if not counts:
            return samples[0], 0
        best_lbl = sorted(counts.keys(), key=lambda k: (-counts[k], first_pos[k]))[0]
        chosen = next(s for s in samples if s["norm_label"] == best_lbl)
        return chosen, counts[best_lbl]

    def _eval_policy_task(policy: str, idx: int) -> dict[str, Any]:
        ex = test_examples[idx]
        prompt = prompts[idx]
        t_start_utc = utc_now()
        t0 = time.perf_counter()
        if policy == "fewshot_parallel5":
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as sp:
                futs = [sp.submit(_single_draw, policy, idx, s, prompt) for s in range(1, 6)]
                samples = [f.result() for f in futs]
            samples.sort(key=lambda x: x["sample_pos"])
            early_stop = 0
        elif policy == "fewshot_stop3_else5":
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as sp:
                futs1 = [sp.submit(_single_draw, policy, idx, s, prompt) for s in range(1, 4)]
                batch1 = [f.result() for f in futs1]
            batch1.sort(key=lambda x: x["sample_pos"])
            nonempty = [b["norm_label"] for b in batch1 if b["norm_label"]]
            if len(nonempty) == 3 and len(set(nonempty)) == 1:
                samples = batch1
                early_stop = 1
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as sp2:
                    futs2 = [sp2.submit(_single_draw, policy, idx, s, prompt) for s in (4, 5)]
                    batch2 = [f.result() for f in futs2]
                samples = sorted(batch1 + batch2, key=lambda x: x["sample_pos"])
                early_stop = 0
        else:
            raise ValueError(policy)

        latency_s = time.perf_counter() - t0
        t_end_utc = utc_now()
        chosen, vote_count = _plurality_pick(samples)
        graded = score_prediction("FiNER", chosen["predicted_answer"], ex["target"])
        return {
            "index": idx,
            "dataset": "FiNER",
            "system": policy,
            "split": "test",
            "correct": int(graded["correct"]),
            "calls_used": len(samples),
            "early_stop": early_stop,
            "vote_count": vote_count,
            "chosen_sample_pos": chosen["sample_pos"],
            "prompt_chars": len(prompt),
            "latency_s": round(latency_s, 6),
            "started_utc": t_start_utc,
            "ended_utc": t_end_utc,
            "cost_usd": round(sum(s["attempt_record"].get("cost_usd", 0.0) for s in samples), 8),
            "unknown_upper_usd": round(sum(s["attempt_record"].get("unknown_upper_usd", 0.0) for s in samples), 8),
            "raw_question": ex.get("raw_question", ""),
            "predicted_answer": chosen["predicted_answer"],
            "target_answer": ex["target"],
            "samples": samples,
        }

    # Randomized paired blocks of 10 tasks with 4 concurrent task workers (matching mh-adaptive-c discipline)
    rng = random.Random(20261215)
    indices = list(range(len(test_examples)))
    rng.shuffle(indices)
    blocks = [indices[i : i + 10] for i in range(0, len(indices), 10)]

    results_by_policy: dict[str, list[dict[str, Any] | None]] = {
        "fewshot_parallel5": [None] * len(test_examples),
        "fewshot_stop3_else5": [None] * len(test_examples),
    }
    for b_idx, blk in enumerate(blocks):
        pair_order = ["fewshot_parallel5", "fewshot_stop3_else5"]
        rng.shuffle(pair_order)
        for pol in pair_order:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = {pool.submit(_eval_policy_task, pol, idx): idx for idx in blk}
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    results_by_policy[pol][idx] = fut.result()
        print(f"  [finer voting] completed block {b_idx+1}/{len(blocks)}", flush=True)

    summary_out: dict[str, Any] = {}
    for pol in ("fewshot_parallel5", "fewshot_stop3_else5"):
        clean = [r for r in results_by_policy[pol] if r is not None]
        lats = sorted(r["latency_s"] for r in clean)
        p50 = statistics.median(lats)
        p95_idx = min(len(lats) - 1, math.ceil(0.95 * len(lats)) - 1)
        summary_out[pol] = {
            "system": pol,
            "dataset": "FiNER",
            "split": "test",
            "n": len(clean),
            "correct": sum(r["correct"] for r in clean),
            "accuracy": sum(r["correct"] for r in clean) / len(clean),
            "total_calls": sum(r["calls_used"] for r in clean),
            "mean_calls": round(sum(r["calls_used"] for r in clean) / len(clean), 3),
            "early_stops": sum(r["early_stop"] for r in clean),
            "early_stopped_wrong": sum(1 for r in clean if r["early_stop"] and not r["correct"]),
            "total_cost_usd": round(sum(r["cost_usd"] for r in clean), 6),
            "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in clean), 6),
            "latency_p50_s": round(p50, 4),
            "latency_p95_s": round(lats[p95_idx], 4),
            "rows": clean,
        }
        print(
            f"  [test] {pol:28s} | FiNER            | "
            f"{summary_out[pol]['correct']:3d}/100 ({summary_out[pol]['accuracy']*100:5.2f}%) | "
            f"calls={summary_out[pol]['mean_calls']:.2f} | p50={p50:.2f}s p95={lats[p95_idx]:.2f}s | "
            f"${summary_out[pol]['total_cost_usd']:.4f}",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary_out


def paired_macro_bootstrap(
    arm_a_by_ds: dict[str, list[int]],
    arm_b_by_ds: dict[str, list[int]],
    draws: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    datasets = sorted(arm_a_by_ds.keys())
    obs_diffs = []
    gains = losses = both_correct = both_wrong = 0
    for ds in datasets:
        a = arm_a_by_ds[ds]
        b = arm_b_by_ds[ds]
        obs_diffs.append((sum(a) / len(a)) - (sum(b) / len(b)))
        for va, vb in zip(a, b):
            if va == 1 and vb == 0:
                gains += 1
            elif va == 0 and vb == 1:
                losses += 1
            elif va == 1 and vb == 1:
                both_correct += 1
            else:
                both_wrong += 1

    point_pp = (sum(obs_diffs) / len(obs_diffs)) * 100.0
    rng = random.Random(seed)
    boot: list[float] = []
    pairs_by_ds = {ds: list(zip(arm_a_by_ds[ds], arm_b_by_ds[ds])) for ds in datasets}
    for _ in range(draws):
        ds_deltas = []
        for ds in datasets:
            pairs = pairs_by_ds[ds]
            n = len(pairs)
            sa = sb = 0
            for _j in range(n):
                va, vb = pairs[rng.randrange(n)]
                sa += va
                sb += vb
            ds_deltas.append((sa - sb) / n)
        boot.append((sum(ds_deltas) / len(ds_deltas)) * 100.0)
    boot.sort()
    lo = boot[int(0.025 * draws)]
    hi = boot[int(0.975 * draws)]
    return {
        "delta_pp": round(point_pp, 4),
        "ci95_pp": [round(lo, 4), round(hi, 4)],
        "paired_counts": {
            "gain": gains,
            "loss": losses,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
        },
    }


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    contract_bytes = CONTRACT_PATH.read_bytes()
    contract_sha = hashlib.sha256(contract_bytes).hexdigest()
    print(f"=== Meta-Harness Forge Search (contract SHA-256: {contract_sha[:16]}...) ===", flush=True)

    api_key = load_api_key()
    gateway = ForgeGateway(api_key, STATE_DIR / "provider_attempts.jsonl")

    train_by_ds = {ds: load_mce_dataset(ds, "train") for ds in MCE_DATASETS}
    val_by_ds = {ds: load_mce_dataset(ds, "val") for ds in MCE_DATASETS}
    test_by_ds = {ds: load_mce_dataset(ds, "test") for ds in MCE_DATASETS}

    # Phase 0: Validation baselines
    print("\n--- Phase 0: Validation Baselines (130 tasks) ---", flush=True)
    system_classes: dict[str, type[MemorySystem]] = {
        "no_memory": NoMemory,
        "fewshot_all": FewShotAll,
    }
    val_results: dict[str, dict[str, dict[str, Any]]] = {}
    diagnostics_lookup: dict[str, dict[str, Any]] = {}
    evolution_rows: list[dict[str, Any]] = []

    for bname in ("no_memory", "fewshot_all"):
        val_results[bname] = {}
        for ds in MCE_DATASETS:
            val_results[bname][ds] = evaluate_system_split(
                system_name=bname,
                cls=system_classes[bname],
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=val_by_ds[ds],
                split_name="val",
                gateway=gateway,
                cache_path=STATE_DIR / "val" / f"{bname}__{ds}.json",
            )
        diagnostics_lookup[bname] = build_anonymized_val_diagnostics(bname, val_results[bname], train_by_ds)
        evolution_rows.append(
            {
                "iteration": 0,
                "system": bname,
                "axis": "baseline",
                "hypothesis": "Upstream baseline comparator",
                "val_macro_percent": diagnostics_lookup[bname]["equal_dataset_macro_val_accuracy_percent"],
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(val_results[bname][ds]["accuracy"] * 100.0, 2)
                    for ds in MCE_DATASETS
                },
                "mean_prompt_chars": round(
                    statistics.mean(val_results[bname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                ),
            }
        )

    def _compute_frontier() -> dict[str, Any]:
        ranked = sorted(
            evolution_rows,
            key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]),
        )
        return {
            "best_system": ranked[0]["system"],
            "best_val_macro_percent": ranked[0]["val_macro_percent"],
            "leaderboard": ranked,
        }

    # Phases 1 & 2: Two Meta-Harness Proposer Iterations (6 candidate systems total)
    proposer_sessions = []
    for iteration in (1, 2):
        print(f"\n--- Phase {iteration}: Meta-Harness Proposer Iteration {iteration} (GLM-5.3) ---", flush=True)
        frontier = _compute_frontier()
        session = run_proposer_iteration(
            iteration=iteration,
            gateway=gateway,
            frontier_summary=frontier,
            evolution_rows=evolution_rows,
            diagnostics_lookup=diagnostics_lookup,
            train_by_ds=train_by_ds,
            val_by_ds=val_by_ds,
            session_cache_path=STATE_DIR / "proposer" / f"iter_{iteration}.json",
        )
        proposer_sessions.append(session)
        for cand in session["submitted_candidates"]:
            cname = cand["name"]
            code = (HERE / cand["file"]).read_text(encoding="utf-8")
            cls = load_candidate_class(cname, code)
            system_classes[cname] = cls
            val_results[cname] = {}
            for ds in MCE_DATASETS:
                val_results[cname][ds] = evaluate_system_split(
                    system_name=cname,
                    cls=cls,
                    dataset=ds,
                    train_examples=train_by_ds[ds],
                    eval_examples=val_by_ds[ds],
                    split_name="val",
                    gateway=gateway,
                    cache_path=STATE_DIR / "val" / f"{cname}__{ds}.json",
                )
            diagnostics_lookup[cname] = build_anonymized_val_diagnostics(cname, val_results[cname], train_by_ds)
            evolution_rows.append(
                {
                    "iteration": iteration,
                    "system": cname,
                    "axis": cand["axis"],
                    "hypothesis": cand["hypothesis"],
                    "code_sha256": cand["code_sha256"],
                    "val_macro_percent": diagnostics_lookup[cname]["equal_dataset_macro_val_accuracy_percent"],
                    "val_by_dataset": {
                        ANON_DATASET_MAP[ds]: round(val_results[cname][ds]["accuracy"] * 100.0, 2)
                        for ds in MCE_DATASETS
                    },
                    "val_by_real_dataset": {
                        ds: round(val_results[cname][ds]["accuracy"] * 100.0, 2)
                        for ds in MCE_DATASETS
                    },
                    "mean_prompt_chars": round(
                        statistics.mean(val_results[cname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                    ),
                }
            )

    # Predeclared selection over proposed candidates (strictly by validation macro accuracy)
    proposed_rows = [r for r in evolution_rows if r["iteration"] > 0]
    proposed_ranked = sorted(
        proposed_rows,
        key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]),
    )
    selected = proposed_ranked[0]
    selected_name = selected["system"]
    selected_cls = system_classes[selected_name]
    print(
        f"\n=== Frozen Validation Winner: {selected_name} "
        f"({selected['val_macro_percent']:.2f}% val macro vs "
        f"{diagnostics_lookup['fewshot_all']['equal_dataset_macro_val_accuracy_percent']:.2f}% fewshot_all) ===",
        flush=True,
    )

    # Phase 3: Final MCE 412-Task Test Evaluation (no_memory, fewshot_all, selected_name)
    print("\n--- Phase 3: MCE 412-Task Test Evaluation (1 call/task, temp=0) ---", flush=True)
    mce_test_results: dict[str, dict[str, dict[str, Any]]] = {}
    for sname in ("no_memory", "fewshot_all", selected_name):
        mce_test_results[sname] = {}
        for ds in MCE_DATASETS:
            mce_test_results[sname][ds] = evaluate_system_split(
                system_name=sname,
                cls=system_classes[sname],
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=test_by_ds[ds],
                split_name="mce_test",
                gateway=gateway,
                cache_path=STATE_DIR / "mce_test" / f"{sname}__{ds}.json",
                keep_public_text=False,
            )

    # Phase 4: Untouched FiNER Out-of-Dataset Transfer (100 public SEC EDGAR XBRL tasks)
    print("\n--- Phase 4: Untouched FiNER Transfer Evaluation (200 train -> 100 test) ---", flush=True)
    finer_train = load_mce_dataset("FiNER", "train")
    finer_test = load_mce_dataset("FiNER", "test")
    finer_1call: dict[str, dict[str, Any]] = {}
    for sname in ("no_memory", "fewshot_all", selected_name):
        finer_1call[sname] = evaluate_system_split(
            system_name=sname,
            cls=system_classes[sname],
            dataset="FiNER",
            train_examples=finer_train,
            eval_examples=finer_test,
            split_name="finer_test",
            gateway=gateway,
            cache_path=STATE_DIR / "finer_test" / f"{sname}__FiNER.json",
            keep_public_text=True,
        )

    finer_voting = run_finer_voting_policies(
        train_examples=finer_train,
        test_examples=finer_test,
        gateway=gateway,
        cache_path=STATE_DIR / "finer_test" / "voting__FiNER.json",
    )

    # Compute summary & paired bootstrap intervals
    mce_arm_vectors = {
        sname: {ds: [r["correct"] for r in mce_test_results[sname][ds]["rows"]] for ds in MCE_DATASETS}
        for sname in ("no_memory", "fewshot_all", selected_name)
    }
    mce_summary = {}
    for sname in ("no_memory", "fewshot_all", selected_name):
        per_ds = {ds: round(mce_test_results[sname][ds]["accuracy"] * 100.0, 4) for ds in MCE_DATASETS}
        mce_summary[sname] = {
            "macro_accuracy_percent": round(statistics.mean(per_ds.values()), 4),
            "per_dataset_percent": per_ds,
            "total_cost_usd": round(sum(mce_test_results[sname][ds]["total_cost_usd"] for ds in MCE_DATASETS), 6),
            "total_unknown_upper_usd": round(
                sum(mce_test_results[sname][ds]["total_unknown_upper_usd"] for ds in MCE_DATASETS), 6
            ),
            "mean_prompt_chars": round(
                statistics.mean(mce_test_results[sname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
            ),
        }

    finer_vectors = {
        "no_memory": {"FiNER": [r["correct"] for r in finer_1call["no_memory"]["rows"]]},
        "fewshot_all": {"FiNER": [r["correct"] for r in finer_1call["fewshot_all"]["rows"]]},
        selected_name: {"FiNER": [r["correct"] for r in finer_1call[selected_name]["rows"]]},
        "fewshot_stop3_else5": {"FiNER": [r["correct"] for r in finer_voting["fewshot_stop3_else5"]["rows"]]},
        "fewshot_parallel5": {"FiNER": [r["correct"] for r in finer_voting["fewshot_parallel5"]["rows"]]},
    }

    # Ledger reconciliation
    ledger_rows = [
        json.loads(line)
        for line in (STATE_DIR / "provider_attempts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_status: dict[str, int] = {}
    for r in ledger_rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1

    final_summary = {
        "schema": "mhforge.search-results/1",
        "campaign": "mh-forge-search-20261215",
        "contract_sha256": contract_sha,
        "completed_utc": utc_now(),
        "validation_search": {
            "tasks": {"USPTO": 30, "Symptom2Disease": 50, "LawBench": 50, "total": 130},
            "evolution_rows": evolution_rows,
            "selected_candidate": selected,
        },
        "mce_412_test": {
            "arms": mce_summary,
            "comparisons": {
                "selected_minus_fewshot_all": paired_macro_bootstrap(
                    mce_arm_vectors[selected_name], mce_arm_vectors["fewshot_all"], seed=20261215
                ),
                "selected_minus_no_memory": paired_macro_bootstrap(
                    mce_arm_vectors[selected_name], mce_arm_vectors["no_memory"], seed=20261216
                ),
                "fewshot_all_minus_no_memory": paired_macro_bootstrap(
                    mce_arm_vectors["fewshot_all"], mce_arm_vectors["no_memory"], seed=20261217
                ),
            },
        },
        "finer_100_untouched_transfer": {
            "arms": {
                "no_memory": {
                    "accuracy_percent": round(finer_1call["no_memory"]["accuracy"] * 100.0, 2),
                    "calls_per_task": 1.0,
                    "cost_usd": finer_1call["no_memory"]["total_cost_usd"],
                    "unknown_upper_usd": finer_1call["no_memory"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_1call["no_memory"]["median_latency_s"],
                    "mean_prompt_chars": finer_1call["no_memory"]["mean_prompt_chars"],
                },
                "fewshot_all": {
                    "accuracy_percent": round(finer_1call["fewshot_all"]["accuracy"] * 100.0, 2),
                    "calls_per_task": 1.0,
                    "cost_usd": finer_1call["fewshot_all"]["total_cost_usd"],
                    "unknown_upper_usd": finer_1call["fewshot_all"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_1call["fewshot_all"]["median_latency_s"],
                    "mean_prompt_chars": finer_1call["fewshot_all"]["mean_prompt_chars"],
                },
                "fewshot_stop3_else5": {
                    "accuracy_percent": round(finer_voting["fewshot_stop3_else5"]["accuracy"] * 100.0, 2),
                    "calls_per_task": finer_voting["fewshot_stop3_else5"]["mean_calls"],
                    "early_stops": finer_voting["fewshot_stop3_else5"]["early_stops"],
                    "early_stopped_wrong": finer_voting["fewshot_stop3_else5"]["early_stopped_wrong"],
                    "cost_usd": finer_voting["fewshot_stop3_else5"]["total_cost_usd"],
                    "unknown_upper_usd": finer_voting["fewshot_stop3_else5"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_voting["fewshot_stop3_else5"]["latency_p50_s"],
                    "latency_p95_s": finer_voting["fewshot_stop3_else5"]["latency_p95_s"],
                },
                "fewshot_parallel5": {
                    "accuracy_percent": round(finer_voting["fewshot_parallel5"]["accuracy"] * 100.0, 2),
                    "calls_per_task": finer_voting["fewshot_parallel5"]["mean_calls"],
                    "cost_usd": finer_voting["fewshot_parallel5"]["total_cost_usd"],
                    "unknown_upper_usd": finer_voting["fewshot_parallel5"]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_voting["fewshot_parallel5"]["latency_p50_s"],
                    "latency_p95_s": finer_voting["fewshot_parallel5"]["latency_p95_s"],
                },
                selected_name: {
                    "accuracy_percent": round(finer_1call[selected_name]["accuracy"] * 100.0, 2),
                    "calls_per_task": 1.0,
                    "cost_usd": finer_1call[selected_name]["total_cost_usd"],
                    "unknown_upper_usd": finer_1call[selected_name]["total_unknown_upper_usd"],
                    "latency_p50_s": finer_1call[selected_name]["median_latency_s"],
                    "mean_prompt_chars": finer_1call[selected_name]["mean_prompt_chars"],
                },
            },
            "comparisons": {
                "selected_minus_fewshot_all": paired_macro_bootstrap(
                    finer_vectors[selected_name], finer_vectors["fewshot_all"], seed=20261218
                ),
                "selected_minus_parallel5": paired_macro_bootstrap(
                    finer_vectors[selected_name], finer_vectors["fewshot_parallel5"], seed=20261219
                ),
                "selected_minus_stop3_else5": paired_macro_bootstrap(
                    finer_vectors[selected_name], finer_vectors["fewshot_stop3_else5"], seed=20261220
                ),
                "parallel5_minus_fewshot_all": paired_macro_bootstrap(
                    finer_vectors["fewshot_parallel5"], finer_vectors["fewshot_all"], seed=20261221
                ),
                "stop3_else5_minus_parallel5": paired_macro_bootstrap(
                    finer_vectors["fewshot_stop3_else5"], finer_vectors["fewshot_parallel5"], seed=20261222
                ),
            },
        },
        "ledger": {
            "attempts_by_status": by_status,
            "solver_observed_usd": round(
                sum(r["cost_usd"] for r in ledger_rows if r["model"] == SOLVER_MODEL), 6
            ),
            "proposer_observed_usd": round(
                sum(r["cost_usd"] for r in ledger_rows if r["model"] == PROPOSER_MODEL), 6
            ),
            "total_observed_usd": round(sum(r["cost_usd"] for r in ledger_rows), 6),
            "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in ledger_rows), 6),
        },
    }

    out_file = RESULTS_DIR / "summary.json"
    out_file.write_text(json.dumps(final_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== Campaign Complete! Summary saved to results/summary.json ===", flush=True)
    print(json.dumps(final_summary["mce_412_test"], indent=2), flush=True)
    print(json.dumps(final_summary["finer_100_untouched_transfer"], indent=2), flush=True)
    print(json.dumps(final_summary["ledger"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
