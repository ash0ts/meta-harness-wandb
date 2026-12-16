#!/usr/bin/env python3
"""Unconfounded multi-seed (K=3 per arm) Meta-Harness A/B study:
Arm A (`scorecard_only`): pure scalar validation accuracy per dataset.
Arm B (`ces_agent_lens`): same scorecard + raw CoreWeave Evaluations (`eval-table-ces`)
row-level validation diffs + raw Agent Lens solver validation span metrics.

Identical zero-hint system prompt in both arms. Pre-commits 1 winning candidate per seed
before evaluating once at temperature=0.0 on:
  1. Held-out MCE-412 test split (plus MCE-411 val-test deduplicated check)
  2. Held-out FiNER-100 SEC XBRL split (200 train / 100 test, 139 tags)
  3. Brand-new blind Banking77-200 transfer split (308 train / 200 test, 77 intents)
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

from datasets import load_dataset  # noqa: E402
from text_classification.agents.fewshot_all import FewShotAll  # noqa: E402
from text_classification.agents.fewshot_memory import FewShotMemory  # noqa: E402
from text_classification.agents.no_memory import NoMemory  # noqa: E402
from text_classification.data.evaluators import (  # noqa: E402
    eval_classification,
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
PREV_CES_DIR = REPO_ROOT / "showcase" / "forge_ces_trace_20261216"
PREV_SEARCH_DIR = REPO_ROOT / "showcase" / "forge_search_20261215"
CONTRACT_PATH = HERE / "research_contract.json"
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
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

SEEDS = (1, 2, 3)
ROUNDS = (1, 2)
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
    "banking77",
)

# Global solver semaphore + shared 429 cooldown gate so queued threads never thundering-herd
GLOBAL_SOLVER_SEM = threading.Semaphore(20)
RATE_LIMIT_LOCK = threading.Lock()
RATE_LIMIT_UNTIL = [0.0]
WANDB_INIT_LOCK = threading.Lock()


class FewShot5(FewShotMemory):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm, max_examples=5)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_api_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    for p in [
        os.environ.get("WANDB_ENV_FILE", ""),
        str(Path.home() / ".env"),
    ]:
        if p and Path(p).exists():
            for line in Path(p).read_text().splitlines():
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
    if dataset == "Banking77":
        ok = bool(eval_classification(wrapped, target))
        return {"correct": ok, "detail": {"correct": ok}}
    raise ValueError(f"Unsupported dataset: {dataset}")


def normalize_vote_label(dataset: str, raw_answer: str) -> str:
    s = (raw_answer or "").strip()
    if dataset == "USPTO":
        parts = sorted({p.strip().lower() for p in s.split(".") if p.strip()})
        return ".".join(parts)
    if dataset == "Symptom2Disease":
        m = re.search(r"\[DIAGNOSIS\](.*?)\[/DIAGNOSIS\]", s, re.I | re.S)
        if m:
            s = m.group(1).strip()
        s = re.sub(r"\s+", " ", s.lower().strip())
        return re.sub(r"[.!?]+$", "", s)
    if dataset == "LawBench":
        m = re.search(r"\[罪名\](.*?)(?:<eoa>|$)", s)
        if m:
            s = m.group(1).strip()
        s = re.sub(r"<eoa>.*", "", s).strip()
        for sep in [";", "；", ",", "，", "、"]:
            if sep in s:
                return ";".join(sorted({p.strip() for p in s.split(sep) if p.strip()}))
        return s
    s = s.lower().strip().replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"[.!?]+$", "", s)


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def load_banking77_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache = STATE_DIR / "banking77_splits.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return d["train"], d["test"]
    ds = load_dataset("PolyAI/banking77")
    label_names = ds["train"].features["label"].names
    labels_str = ", ".join(label_names)

    def _build(rows: list[dict[str, Any]], n_total: int, seed: int) -> list[dict[str, Any]]:
        by_lbl: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            by_lbl.setdefault(int(r["label"]), []).append(r)
        rng = random.Random(seed)
        for v in by_lbl.values():
            rng.shuffle(v)
        out = []
        idx = 0
        while len(out) < n_total:
            progressed = False
            for lbl in sorted(by_lbl):
                if idx < len(by_lbl[lbl]) and len(out) < n_total:
                    ex = by_lbl[lbl][idx]
                    q = str(ex["text"]).strip()
                    target = label_names[lbl]
                    prompt = (
                        "You are a customer service intent classifier for a digital bank. "
                        "Classify the customer query into exactly one intent.\n\n"
                        f"Possible intents: {labels_str}\n\n"
                        f"Customer query:\n{q}\n\n"
                        'You MUST respond with a valid JSON object containing exactly two fields:\n'
                        '1. "reasoning": Your step-by-step analysis (string)\n'
                        '2. "final_answer": The intent name exactly as listed above (string)'
                    )
                    out.append({"input": prompt, "target": target, "raw_question": q, "context": ""})
                    progressed = True
            idx += 1
            if not progressed:
                break
        rng.shuffle(out)
        return out

    b_train = _build(list(ds["train"]), 308, seed=20261216)
    b_test = _build(list(ds["test"]), 200, seed=20261217)
    # Remove any accidental raw_question collision just in case upstream PolyAI has duplicates
    tr_qs = {x["raw_question"] for x in b_train}
    b_test = [x for x in b_test if x["raw_question"] not in tr_qs]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"train": b_train, "test": b_test}, ensure_ascii=False, indent=2), encoding="utf-8")
    return b_train, b_test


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
        backoffs = [3.0, 6.0, 10.0, 15.0, 22.0, 30.0, 40.0, 50.0, 65.0, 80.0]
        last_err = None
        use_sem = model == SOLVER_MODEL
        for attempt_idx in range(len(backoffs) + 1):
            with RATE_LIMIT_LOCK:
                wait_rl = RATE_LIMIT_UNTIL[0] - time.monotonic()
            if wait_rl > 0:
                time.sleep(wait_rl + random.uniform(0.1, 1.5))
            started_utc = utc_now()
            t0 = time.perf_counter()
            req = urllib.request.Request(
                FORGE_BASE_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    "OpenAI-Project": OPENAI_PROJECT,
                    "User-Agent": "mhforge-clean-ab-20261216/1.0",
                },
                method="POST",
            )
            try:
                if use_sem:
                    with GLOBAL_SOLVER_SEM:
                        with RATE_LIMIT_LOCK:
                            wait_rl2 = RATE_LIMIT_UNTIL[0] - time.monotonic()
                        if wait_rl2 > 0:
                            time.sleep(wait_rl2)
                        with urllib.request.urlopen(req, timeout=240) as resp:
                            raw_bytes = resp.read()
                else:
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
                if is_rate_limit:
                    with RATE_LIMIT_LOCK:
                        RATE_LIMIT_UNTIL[0] = max(RATE_LIMIT_UNTIL[0], time.monotonic() + 6.0)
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
                    jitter = ((hash(call_tag) & 0xFF) / 255.0) * 2.0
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
        parsed = parse_harmony_response(raw_content) if raw_content else ""
        with lock:
            trace_sink.append(
                {
                    "prompt_len": len(prompt),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                    "raw_content": raw_content,
                    "parsed_content": parsed,
                    "attempt_record": res["attempt_record"],
                }
            )
        return parsed

    return _call


def load_candidate_class(name: str, code: str) -> type[MemorySystem]:
    low = code.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            raise ValueError(f"Candidate code contains forbidden domain-specific term: {term!r}")

    tree = ast.parse(code)
    banned_imports = {
        "os", "sys", "subprocess", "socket", "urllib", "http", "requests",
        "httpx", "openai", "litellm", "wandb", "weave", "pathlib", "shutil", "glob",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_imports:
                    raise ValueError(f"Forbidden import in candidate harness: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in banned_imports:
                raise ValueError(f"Forbidden import-from in candidate harness: {node.module}")

    normalized_code = (
        code.replace("from ..memory_system import", "from text_classification.memory_system import")
        .replace("from ..llm import", "from text_classification.llm import")
    )
    mod_name = f"_mh_clean_{name}_{hashlib.md5(normalized_code.encode()).hexdigest()[:8]}"
    mod = types.ModuleType(mod_name)
    mod.__package__ = "text_classification.agents"
    exec(compile(normalized_code, f"<candidate:{name}>", "exec"), mod.__dict__)
    subclasses = [
        obj
        for obj in mod.__dict__.values()
        if isinstance(obj, type) and issubclass(obj, MemorySystem) and obj is not MemorySystem
    ]
    if len(subclasses) != 1:
        raise ValueError(f"Expected exactly 1 MemorySystem subclass, found {len(subclasses)}")
    return subclasses[0]


def verify_and_prototype_candidate(
    name: str,
    code: str,
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,48}", name):
        raise ValueError("candidate_name must match ^[a-z][a-z0-9_]{2,48}$")
    cls = load_candidate_class(name, code)

    for ds in MCE_DATASETS:
        train_items = train_by_ds[ds]
        val_items = val_by_ds[ds]
        learn_calls = {"n": 0}

        def dummy_learn_llm(_p: str) -> str:
            learn_calls["n"] += 1
            raise RuntimeError("LLM calls inside learn_from_batch are forbidden")

        # Cold-start check
        cold_calls = {"n": 0}

        def dummy_cold_llm(p: str) -> str:
            cold_calls["n"] += 1
            if cold_calls["n"] > 1:
                raise RuntimeError("predict() exceeded 1 LLM call on cold start")
            return json.dumps({"reasoning": "ok", "final_answer": train_items[0]["target"]})

        cold_mem = cls(dummy_cold_llm)
        ans0, _ = cold_mem.predict(val_items[0]["input"])
        if not isinstance(ans0, str):
            raise RuntimeError("predict() first return value must be str")

        mem = cls(dummy_learn_llm)
        batch = [
            {
                "input": ex["input"],
                "raw_question": ex.get("raw_question", ex["input"]),
                "prediction": "",
                "ground_truth": ex["target"],
                "was_correct": False,
                "metadata": {},
            }
            for ex in train_items
        ]
        mem.learn_from_batch(batch)
        if learn_calls["n"] != 0:
            raise RuntimeError("learn_from_batch triggered LLM calls")
        ctx_len = int(mem.get_context_length())
        if ctx_len > 30000:
            raise RuntimeError(f"get_context_length()={ctx_len} exceeds 30,000-character limit")

        state_blob = mem.get_state()
        if not isinstance(state_blob, str):
            raise RuntimeError("get_state() must return a JSON string")

        for j in range(min(5, len(val_items))):
            p_calls = {"n": 0}

            def dummy_pred_llm(p: str) -> str:
                p_calls["n"] += 1
                if p_calls["n"] > 1:
                    raise RuntimeError("predict() exceeded 1 LLM call per example")
                raw_in_len = len(val_items[j]["input"])
                if len(p) - raw_in_len > 31500:
                    raise RuntimeError(
                        f"Injected memory + wrapper ({len(p) - raw_in_len} chars) exceeds 30,000-char memory limit"
                    )
                return json.dumps({"reasoning": "ok", "final_answer": train_items[0]["target"]})

            mem2 = cls(dummy_pred_llm)
            mem2.set_state(state_blob)
            pred, _ = mem2.predict(val_items[j]["input"])
            if not isinstance(pred, str):
                raise RuntimeError("predict() first return value must be str")

    return {"valid": True}


def _normalize_cached_eval(existing: dict[str, Any]) -> dict[str, Any]:
    rows = existing.get("rows") or []
    for r in rows:
        if "wall_s" not in r:
            r["wall_s"] = round(float(r.get("latency_s", 0.0)), 6)
        if "target" not in r and "target_answer" in r:
            r["target"] = r["target_answer"]
        if "calls" not in r:
            r["calls"] = int(r.get("calls_used", 1))
        r.setdefault("prompt_tokens", 0)
        r.setdefault("completion_tokens", 0)
        r.setdefault("empty_answer", 0)
    existing.setdefault("total_prompt_tokens", sum(int(r.get("prompt_tokens") or 0) for r in rows))
    existing.setdefault("total_completion_tokens", sum(int(r.get("completion_tokens") or 0) for r in rows))
    existing.setdefault("p50_wall_s", float(existing.get("median_latency_s", 0.0)))
    existing.setdefault("p95_wall_s", float(existing.get("p95_latency_s", 0.0)))
    return existing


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
        existing = _normalize_cached_eval(json.loads(cache_path.read_text(encoding="utf-8")))
        bad_indices = [
            i
            for i, r in enumerate(existing.get("rows") or [])
            if "Forge chat failed" in (r.get("error") or "")
        ]
        if not bad_indices:
            return existing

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
            if "Forge chat failed" in str(exc):
                raise
            answer = ""
            err_msg = f"{type(exc).__name__}: {exc}"
        wall_s = time.perf_counter() - t0
        if len(traces) > 1:
            raise RuntimeError(f"Contract violation: {system_name} made {len(traces)} LLM calls on item {idx}")

        graded = score_prediction(dataset, answer, ex["target"])
        att = traces[0]["attempt_record"] if traces else {}
        prompt_len = traces[0]["prompt_len"] if traces else 0
        raw_in_len = len(ex["input"])
        rec: dict[str, Any] = {
            "index": idx,
            "correct": int(graded["correct"]),
            "score_detail": graded["detail"],
            "calls": len(traces),
            "prompt_chars": prompt_len,
            "injected_chars": max(0, prompt_len - raw_in_len),
            "wall_s": round(wall_s, 6),
            "prompt_tokens": att.get("prompt_tokens") or 0,
            "completion_tokens": att.get("completion_tokens") or 0,
            "cost_usd": att.get("cost_usd") or 0.0,
            "unknown_upper_usd": att.get("unknown_upper_usd") or 0.0,
            "empty_answer": int(not bool((answer or "").strip())),
            "error": err_msg,
        }
        if keep_text:
            rec["raw_question"] = ex.get("raw_question", ex["input"])
            rec["target"] = ex["target"]
            rec["predicted_answer"] = (answer or "").strip()
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(_run_one, i, eval_examples[i]): i for i in indices_to_run}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            rows[i] = fut.result()

    clean_rows = [r for r in rows if r is not None]
    acc = sum(r["correct"] for r in clean_rows) / max(1, len(clean_rows))
    out = {
        "system": system_name,
        "dataset": dataset,
        "split": split_name,
        "n": len(clean_rows),
        "accuracy": round(acc, 6),
        "correct_count": sum(r["correct"] for r in clean_rows),
        "mean_calls": round(sum(r["calls"] for r in clean_rows) / max(1, len(clean_rows)), 4),
        "mean_prompt_chars": round(sum(r["prompt_chars"] for r in clean_rows) / max(1, len(clean_rows)), 1),
        "mean_injected_chars": round(sum(r["injected_chars"] for r in clean_rows) / max(1, len(clean_rows)), 1),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in clean_rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in clean_rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in clean_rows), 6),
        "total_unknown_upper_usd": round(sum(r["unknown_upper_usd"] for r in clean_rows), 6),
        "p50_wall_s": round(percentile([r["wall_s"] for r in clean_rows], 0.50), 4),
        "p95_wall_s": round(percentile([r["wall_s"] for r in clean_rows], 0.95), 4),
        "rows": clean_rows,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def log_validation_ces_evaltable(
    *,
    api_key: str,
    system_name: str,
    val_eval_by_ds: dict[str, dict[str, Any]],
    ces_meta_cache_path: Path,
) -> dict[str, Any]:
    if ces_meta_cache_path.exists():
        return json.loads(ces_meta_cache_path.read_text(encoding="utf-8"))

    import tempfile
    import wandb
    from wandb.apis.public.service_api import ServiceApi

    os.environ["WANDB_API_KEY"] = api_key
    os.environ["WANDB_BASE_URL"] = WANDB_BASE_URL
    os.environ["WANDB_EVALUATIONS_BACKEND_URL"] = CES_BASE_URL
    os.environ["WANDB_SILENT"] = "true"

    settings = wandb.Settings(
        api_key=api_key,
        base_url=WANDB_BASE_URL,
        disable_git=True,
        save_code=False,
        console="off",
    )
    slug = re.sub(r"[^a-z0-9]+", "-", system_name.lower()).strip("-")[:36]
    sh = hashlib.md5(f"clean-ab-{system_name}".encode()).hexdigest()[:6]
    run_id = f"mh-clean-val-{slug}-{sh}"

    columns = [
        "case_id",
        "dataset_id",
        "question_excerpt",
        "gold_label",
        "predicted_label",
        "exact_match",
        "prompt_chars",
        "wall_s",
    ]
    data_rows = []
    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        for r in val_eval_by_ds[ds]["rows"]:
            q_exc = scrub_forbidden_terms((r.get("raw_question") or "")[:360])
            gold = scrub_forbidden_terms((r.get("target") or "")[:200])
            pred = scrub_forbidden_terms((r.get("predicted_answer") or "")[:200])
            data_rows.append(
                [
                    f"{anon}_{r['index']:03d}",
                    anon,
                    q_exc,
                    gold,
                    pred,
                    int(r["correct"]),
                    int(r["prompt_chars"]),
                    round(float(r["wall_s"]), 3),
                ]
            )

    with WANDB_INIT_LOCK, tempfile.TemporaryDirectory() as td:
        run = wandb.init(
            entity=PRIVATE_ENTITY,
            project=PRIVATE_PROJECT,
            id=run_id,
            name=f"clean-val-{system_name}",
            job_type="ces_clean_val_eval",
            dir=td,
            resume="allow",
            settings=settings,
        )
        et = wandb.EvalTable(
            columns=columns,
            data=data_rows,
            input_columns=["case_id", "dataset_id", "question_excerpt", "gold_label"],
            output_columns=["predicted_label", "prompt_chars", "wall_s"],
            score_columns=["exact_match"],
            backend="ces",
            unsupported_media_mode="raise",
        )
        run.log({"mce_clean_ab_val_eval": et})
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
    ces_meta_cache_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [CES val] logged {system_name} -> evaluation_version_id={meta['history_value']['evaluation_version_id']}",
        flush=True,
    )
    return meta


def fetch_ces_version_rows_by_case(api_key: str, scope_id: str, evaluation_version_id: str) -> dict[str, dict[str, Any]]:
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
                by_case[cid] = {"input": inp, "output": out, "scores": scores_named}
            if not page.next_cursor:
                break
            cursor = page.next_cursor
    return by_case


def build_raw_ces_eval_diff(
    *,
    api_key: str,
    candidate_meta: dict[str, Any],
    reference_meta: dict[str, Any],
    max_cases_per_dataset: int = 4,
) -> dict[str, Any]:
    """Pure, unannotated CoreWeave Evaluations (`eval-table-ces`) row diff readback."""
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
        for cid in cids:
            cr = cand_rows[cid]
            rr = ref_rows[cid]
            cok = int(cr["scores"].get("exact_match", 0))
            rok = int(rr["scores"].get("exact_match", 0))
            rec = {
                "case_id": cid,
                "question_excerpt": cr["input"].get("question_excerpt", ""),
                "gold_label": cr["input"].get("gold_label", ""),
                "candidate_prediction": cr["output"].get("predicted_label", ""),
                "reference_prediction": rr["output"].get("predicted_label", ""),
                "candidate_exact_match": cok,
                "reference_exact_match": rok,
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
        by_anon[anon] = {
            "n_val": len(cids),
            "candidate_accuracy_percent": round(c_acc, 2),
            "reference_accuracy_percent": round(r_acc, 2),
            "paired_counts": {
                "wins_vs_reference": len(wins),
                "regressions_vs_reference": len(losses),
                "both_correct": len(both_ok),
                "both_wrong": len(both_bad),
            },
            "sample_regressions_and_errors": (losses + both_bad)[:max_cases_per_dataset],
            "sample_wins": wins[:2],
        }

    return {
        "source": "CoreWeave Evaluations (CES eval-table-ces)",
        "candidate_system": candidate_meta["system"],
        "candidate_evaluation_version_id": candidate_meta["history_value"]["evaluation_version_id"],
        "reference_system": reference_meta["system"],
        "reference_evaluation_version_id": reference_meta["history_value"]["evaluation_version_id"],
        "candidate_macro_val_percent": round(statistics.mean(cand_accs), 2),
        "reference_macro_val_percent": round(statistics.mean(ref_accs), 2),
        "datasets": by_anon,
    }


def build_raw_agent_lens_spans(
    system_name: str,
    val_eval_by_ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Pure, unannotated solver span aggregates (zero script/CJK classifiers, zero label-topology hints)."""
    by_ds: dict[str, Any] = {}
    accs: list[float] = []
    for ds in MCE_DATASETS:
        anon = ANON_DATASET_MAP[ds]
        ev = val_eval_by_ds[ds]
        rows = ev["rows"]
        accs.append(ev["accuracy"])
        p_chars = [float(r["prompt_chars"]) for r in rows]
        inj_chars = [float(r["injected_chars"]) for r in rows]
        walls = [float(r["wall_s"]) for r in rows]
        by_ds[anon] = {
            "n_spans": len(rows),
            "val_accuracy_percent": round(ev["accuracy"] * 100.0, 2),
            "prompt_chars": {
                "min": int(min(p_chars)),
                "p10": round(percentile(p_chars, 0.10), 1),
                "p50": round(percentile(p_chars, 0.50), 1),
                "mean": round(statistics.mean(p_chars), 1),
                "p90": round(percentile(p_chars, 0.90), 1),
                "max": int(max(p_chars)),
            },
            "injected_memory_chars": {
                "min": int(min(inj_chars)),
                "p50": round(percentile(inj_chars, 0.50), 1),
                "mean": round(statistics.mean(inj_chars), 1),
                "p90": round(percentile(inj_chars, 0.90), 1),
                "max": int(max(inj_chars)),
            },
            "prompt_tokens_mean": round(ev["total_prompt_tokens"] / max(1, len(rows)), 1),
            "completion_tokens_mean": round(ev["total_completion_tokens"] / max(1, len(rows)), 1),
            "latency_s": {
                "p50": round(percentile(walls, 0.50), 3),
                "p95": round(percentile(walls, 0.95), 3),
            },
            "empty_output_spans": sum(int(r["empty_answer"]) for r in rows),
        }
    return {
        "source": "CoreWeave Agent Lens solver span summary",
        "system": system_name,
        "equal_dataset_macro_val_percent": round(statistics.mean(accs) * 100.0, 2),
        "datasets": by_ds,
    }


SHARED_PROPOSER_PROMPT_TEMPLATE = """You are an autonomous Meta-Harness Proposer Agent writing Python `MemorySystem` modules for in-context classification.
Follow every rule strictly:
1. {inspection_instruction}
2. Propose EXACTLY 3 genuinely distinct `MemorySystem` mechanisms for this round (not constant-only parameter tweaks).
3. HARD INVARIANTS enforced by `prototype_candidate`:
   - Subclass `MemorySystem` (`from text_classification.memory_system import MemorySystem, extract_json_field` and `from text_classification.llm import LLMCallable`).
   - ZERO LLM calls in `learn_from_batch(self, batch_results)` (use Python standard library only; no numpy/sklearn).
   - At most 1 LLM call in `predict(self, input: str)` via `self.call_llm(prompt)` and extract the answer via `extract_json_field(response, "final_answer")`.
   - `get_context_length()` and formatted in-context demonstrations MUST stay <= 30,000 characters (`MAX_CHARS = 30000`).
   - `get_state()` and `set_state(state)` MUST serialize and restore all learned state cleanly as JSON strings.
   - Keep code 100% domain-agnostic: never include benchmark or domain-specific names in code, comments, or prompts.
   - Preserve cold-start safety (`predict` must work even if `learn_from_batch` has not been called).
4. Prototype ONE candidate per turn (concise clean stdlib Python, <= 140 lines) via `prototype_candidate` until 3 distinct candidates return `valid: true`.
5. Call `submit_iteration_candidates` with your 3 validated candidate names."""


def build_proposer_system_prompt(arm: str) -> str:
    if arm == "scorecard_only":
        instr = "First call `read_search_state` to review the reference `FewShotMemory` implementation and validation accuracy scores across `Dataset_1`, `Dataset_2`, and `Dataset_3`."
    elif arm == "ces_agent_lens":
        instr = "First call `read_search_state`, `inspect_ces_eval_diff`, and `inspect_agent_lens_spans` on existing systems (such as `fewshot_all` and prior candidates) to review the reference `FewShotMemory` implementation, validation row diffs, and solver span metrics across `Dataset_1`, `Dataset_2`, and `Dataset_3`."
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return SHARED_PROPOSER_PROMPT_TEMPLATE.format(inspection_instruction=instr)


def run_proposer_round(
    *,
    arm: str,
    seed: int,
    round_idx: int,
    api_key: str,
    gateway: ForgeGateway,
    frontier_summary: dict[str, Any],
    evolution_rows: list[dict[str, Any]],
    ces_meta_lookup: dict[str, dict[str, Any]],
    span_lookup: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
    traj_dir: Path,
) -> dict[str, Any]:
    session_cache = traj_dir / f"proposer_round_{round_idx}.json"
    if session_cache.exists():
        return json.loads(session_cache.read_text(encoding="utf-8"))

    cand_dir = traj_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    PUBLIC_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    baseline_code = (REF_ROOT / "text_classification" / "agents" / "fewshot_memory.py").read_text(encoding="utf-8")

    validated_store: dict[str, dict[str, Any]] = {}
    submitted: list[dict[str, Any]] = []
    span_events: list[dict[str, Any]] = []
    diff_cache: dict[tuple[str, str], dict[str, Any]] = {}

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "read_search_state",
                "description": "Read validation accuracy scorecard and reference FewShotMemory implementation.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    if arm == "ces_agent_lens":
        tools.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_ces_eval_diff",
                        "description": "Read validation row-level diffs from CoreWeave Evaluations (CES EvalTables) comparing `system_name` against `reference_system` across Dataset_1..3.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "system_name": {"type": "string"},
                                "reference_system": {"type": "string"},
                            },
                            "required": ["system_name"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_agent_lens_spans",
                        "description": "Read solver validation span aggregates (prompt_chars, injected_memory_chars, tokens, latency_s, empty_output_spans) from Agent Lens for `system_name`.",
                        "parameters": {
                            "type": "object",
                            "properties": {"system_name": {"type": "string"}},
                            "required": ["system_name"],
                        },
                    },
                },
            ]
        )
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "prototype_candidate",
                    "description": "Validate a Python MemorySystem module against AST, cold-start, JSON state, 1-call, and 30,000-character rules.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "candidate_name": {
                                "type": "string",
                                "description": "snake_case module identifier",
                            },
                            "code": {"type": "string", "description": "Complete Python module source"},
                        },
                        "required": ["candidate_name", "code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_iteration_candidates",
                    "description": "Submit 3 validated candidate names for validation benchmarking.",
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
    )

    existing_names = [r["system"] for r in evolution_rows]
    user_msg = (
        f"Trajectory seed={seed} | Round {round_idx} of 2.\n"
        f"Evaluated systems so far: {existing_names}.\n"
        "Inspect available state, prototype 3 distinct valid `MemorySystem` modules, and submit them."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_proposer_system_prompt(arm)},
        {"role": "user", "content": user_msg},
    ]

    # Strip prompt-char fields from evolution_rows so scorecard_only sees ONLY scalar accuracies
    public_scorecard_rows = [
        {
            "system": r["system"],
            "round": r["round"],
            "val_macro_percent": r["val_macro_percent"],
            "val_by_dataset": r["val_by_dataset"],
        }
        for r in evolution_rows
    ]

    for turn_idx in range(1, 20):
        res = gateway.chat(
            model=PROPOSER_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=32768,
            reasoning_effort="low",
            tools=tools,
            call_tag=f"proposer.{arm}.s{seed}.r{round_idx}.t{turn_idx:02d}",
        )
        choice = (res["response"].get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        span_events.append(
            {
                "turn": turn_idx,
                "assistant_content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": tool_calls,
                "attempt_record": res["attempt_record"],
            }
        )

        if not tool_calls:
            if submitted:
                break
            messages.append(
                {
                    "role": "user",
                    "content": f"Validated so far: {list(validated_store.keys())}. Prototype until 3 candidates are valid, then call `submit_iteration_candidates`.",
                }
            )
            continue

        for tc in tool_calls:
            fn = tc.get("function") or {}
            fn_name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            t_tool0 = time.perf_counter()
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception as exc:  # noqa: BLE001
                args = None
                tool_out: dict[str, Any] = {"error": f"Invalid JSON arguments: {exc}"}

            if args is not None:
                try:
                    if fn_name == "read_search_state":
                        tool_out = {
                            "frontier_val": frontier_summary,
                            "scorecard_rows": public_scorecard_rows,
                            "reference_fewshot_memory_code": baseline_code,
                        }
                    elif fn_name == "inspect_ces_eval_diff" and arm == "ces_agent_lens":
                        sname = str(args.get("system_name") or "")
                        ref_name = str(args.get("reference_system") or "fewshot_all")
                        if sname not in ces_meta_lookup:
                            tool_out = {"error": f"Unknown system {sname!r}. Available: {list(ces_meta_lookup.keys())}"}
                        elif ref_name not in ces_meta_lookup:
                            tool_out = {"error": f"Unknown reference {ref_name!r}. Available: {list(ces_meta_lookup.keys())}"}
                        else:
                            ckey = (sname, ref_name)
                            if ckey not in diff_cache:
                                diff_cache[ckey] = build_raw_ces_eval_diff(
                                    api_key=api_key,
                                    candidate_meta=ces_meta_lookup[sname],
                                    reference_meta=ces_meta_lookup[ref_name],
                                )
                            tool_out = diff_cache[ckey]
                    elif fn_name == "inspect_agent_lens_spans" and arm == "ces_agent_lens":
                        sname = str(args.get("system_name") or "")
                        if sname not in span_lookup:
                            tool_out = {"error": f"Unknown system {sname!r}. Available: {list(span_lookup.keys())}"}
                        else:
                            tool_out = span_lookup[sname]
                    elif fn_name == "prototype_candidate":
                        raw_cname = str(args.get("candidate_name") or "").strip()
                        code = str(args.get("code") or "")
                        verify_and_prototype_candidate(raw_cname, code, train_by_ds, val_by_ds)
                        full_name = f"{arm[:5]}_s{seed}_r{round_idx}_{raw_cname}"[:48]
                        (cand_dir / f"{full_name}.py").write_text(code, encoding="utf-8")
                        (PUBLIC_CANDIDATES_DIR / f"{full_name}.py").write_text(code, encoding="utf-8")
                        validated_store[raw_cname] = {
                            "raw_name": raw_cname,
                            "name": full_name,
                            "code": code,
                            "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()[:16],
                        }
                        tool_out = {
                            "valid": True,
                            "candidate_name": raw_cname,
                            "validated_count": len(validated_store),
                        }
                    elif fn_name == "submit_iteration_candidates":
                        names = list(args.get("candidate_names") or [])
                        if len(set(names)) != 3:
                            raise ValueError("Must submit exactly 3 distinct candidate names")
                        missing = [n for n in names if n not in validated_store]
                        if missing:
                            raise ValueError(
                                f"Candidates did not pass prototype_candidate: {missing}; valid={list(validated_store.keys())}"
                            )
                        submitted = [validated_store[n] for n in names]
                        tool_out = {"submitted": [x["name"] for x in submitted], "status": "locked_for_val"}
                    else:
                        tool_out = {"error": f"Unknown tool: {fn_name}"}
                except Exception as exc:  # noqa: BLE001
                    tool_out = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{turn_idx}",
                    "name": fn_name,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
            )
            span_events[-1].setdefault("tool_results", []).append(
                {
                    "tool_name": fn_name,
                    "duration_s": round(time.perf_counter() - t_tool0, 4),
                    "result_preview": json.dumps(tool_out, ensure_ascii=False)[:700],
                }
            )
        if submitted:
            break

    if not submitted:
        if len(validated_store) >= 3:
            submitted = list(validated_store.values())[:3]
        else:
            raise RuntimeError(
                f"{arm} seed={seed} round={round_idx} ended with only {len(validated_store)} valid candidates"
            )

    out = {
        "arm": arm,
        "seed": seed,
        "round": round_idx,
        "submitted": submitted,
        "turns": len(span_events),
        "span_events": span_events,
    }
    session_cache.parent.mkdir(parents=True, exist_ok=True)
    session_cache.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_single_trajectory(
    *,
    arm: str,
    seed: int,
    api_key: str,
    gateway: ForgeGateway,
    base_val_results: dict[str, dict[str, dict[str, Any]]],
    base_ces_meta: dict[str, dict[str, Any]],
    base_spans: dict[str, dict[str, Any]],
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    traj_dir = STATE_DIR / "trajectories" / f"{arm}_seed{seed}"
    summary_cache = traj_dir / "trajectory_summary.json"
    if summary_cache.exists():
        return json.loads(summary_cache.read_text(encoding="utf-8"))

    ces_meta_lookup = dict(base_ces_meta)
    span_lookup = dict(base_spans)
    evolution_rows: list[dict[str, Any]] = []
    for bname in ("no_memory", "fewshot_5", "fewshot_all"):
        macro_v = statistics.mean(base_val_results[bname][ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
        evolution_rows.append(
            {
                "system": bname,
                "round": 0,
                "val_macro_percent": round(macro_v, 2),
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(base_val_results[bname][ds]["accuracy"] * 100.0, 2)
                    for ds in MCE_DATASETS
                },
                "mean_prompt_chars": round(
                    statistics.mean(base_val_results[bname][ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                ),
            }
        )

    def _frontier() -> dict[str, Any]:
        ranked = sorted(evolution_rows, key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]))
        per_ds = {}
        for anon in ("Dataset_1", "Dataset_2", "Dataset_3"):
            best_r = max(evolution_rows, key=lambda r: r["val_by_dataset"][anon])
            per_ds[anon] = {"best_system": best_r["system"], "val_percent": best_r["val_by_dataset"][anon]}
        return {
            "best_overall_system": ranked[0]["system"],
            "best_overall_val_macro_percent": ranked[0]["val_macro_percent"],
            "per_dataset_best": per_ds,
        }

    candidate_records: list[dict[str, Any]] = []
    for r_idx in ROUNDS:
        print(f"  [{arm} | seed={seed} | round={r_idx}] running GLM-5.3 proposer...", flush=True)
        prop = run_proposer_round(
            arm=arm,
            seed=seed,
            round_idx=r_idx,
            api_key=api_key,
            gateway=gateway,
            frontier_summary=_frontier(),
            evolution_rows=evolution_rows,
            ces_meta_lookup=ces_meta_lookup,
            span_lookup=span_lookup,
            train_by_ds=train_by_ds,
            val_by_ds=val_by_ds,
            traj_dir=traj_dir,
        )
        sub_classes = {sub["name"]: load_candidate_class(sub["name"], sub["code"]) for sub in prop["submitted"]}
        c_val_all: dict[str, dict[str, dict[str, Any]]] = {sub["name"]: {} for sub in prop["submitted"]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as val_pool:
            vfuts = {
                val_pool.submit(
                    evaluate_system_split,
                    system_name=sub["name"],
                    cls=sub_classes[sub["name"]],
                    dataset=ds,
                    train_examples=train_by_ds[ds],
                    eval_examples=val_by_ds[ds],
                    split_name="val",
                    gateway=gateway,
                    cache_path=traj_dir / "val" / f"{sub['name']}__{ds}.json",
                    concurrency=12,
                    keep_text=True,
                ): (sub["name"], ds)
                for sub in prop["submitted"]
                for ds in MCE_DATASETS
            }
            for vf in concurrent.futures.as_completed(vfuts):
                cn_k, ds_k = vfuts[vf]
                c_val_all[cn_k][ds_k] = vf.result()

        for sub in prop["submitted"]:
            cname = sub["name"]
            c_val = c_val_all[cname]
            if arm == "ces_agent_lens":
                ces_meta_lookup[cname] = log_validation_ces_evaltable(
                    api_key=api_key,
                    system_name=cname,
                    val_eval_by_ds=c_val,
                    ces_meta_cache_path=traj_dir / "ces_val" / f"{cname}.json",
                )
                span_lookup[cname] = build_raw_agent_lens_spans(cname, c_val)
            macro_v = statistics.mean(c_val[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
            row_rec = {
                "system": cname,
                "raw_name": sub["raw_name"],
                "round": r_idx,
                "code_sha256": sub["sha256"],
                "val_macro_percent": round(macro_v, 2),
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(c_val[ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "val_by_real_dataset": {
                    ds: round(c_val[ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "mean_prompt_chars": round(
                    statistics.mean(c_val[ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1
                ),
            }
            evolution_rows.append(row_rec)
            candidate_records.append(row_rec)
            print(
                f"    -> {cname}: val_macro={row_rec['val_macro_percent']:.2f}% {row_rec['val_by_real_dataset']} chars={row_rec['mean_prompt_chars']}",
                flush=True,
            )

    winner = sorted(candidate_records, key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]))[0]
    traj_summary = {
        "arm": arm,
        "seed": seed,
        "candidates": candidate_records,
        "precommitted_winner": winner,
    }
    summary_cache.write_text(json.dumps(traj_summary, indent=2), encoding="utf-8")
    print(
        f"  [{arm} | seed={seed}] PRE-COMMITTED WINNER: {winner['system']} ({winner['val_macro_percent']:.2f}% val)",
        flush=True,
    )
    return traj_summary


def paired_bootstrap_ci(
    vec_a: dict[str, list[int]],
    vec_b: dict[str, list[int]],
    *,
    n_boot: int = 10000,
    seed: int = 20261216,
) -> dict[str, Any]:
    datasets = sorted(vec_a.keys())
    obs_a = statistics.mean(sum(vec_a[d]) / len(vec_a[d]) for d in datasets) * 100.0
    obs_b = statistics.mean(sum(vec_b[d]) / len(vec_b[d]) for d in datasets) * 100.0
    delta = obs_a - obs_b

    gain = loss = both_ok = both_bad = 0
    for d in datasets:
        for a, b in zip(vec_a[d], vec_b[d]):
            if a == 1 and b == 0:
                gain += 1
            elif a == 0 and b == 1:
                loss += 1
            elif a == 1 and b == 1:
                both_ok += 1
            else:
                both_bad += 1

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        ds_diffs = []
        for d in datasets:
            n = len(vec_a[d])
            da = vec_a[d]
            db = vec_b[d]
            s_diff = 0
            for _j in range(n):
                idx = rng.randrange(n)
                s_diff += da[idx] - db[idx]
            ds_diffs.append((s_diff / n) * 100.0)
        boots.append(sum(ds_diffs) / len(ds_diffs))
    boots.sort()
    return {
        "mean_a_percent": round(obs_a, 2),
        "mean_b_percent": round(obs_b, 2),
        "delta_pp": round(delta, 2),
        "ci95_pp": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
        "paired_counts": {"gain": gain, "loss": loss, "both_correct": both_ok, "both_wrong": both_bad},
    }


def paired_seed_averaged_bootstrap_ci(
    arm_a_vecs: list[dict[str, list[int]]],
    arm_b_vecs: list[dict[str, list[int]]],
    *,
    n_boot: int = 10000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Bootstrap CI over items for the K-seed expected accuracy difference between Arm A and Arm B."""
    datasets = sorted(arm_a_vecs[0].keys())
    ka = len(arm_a_vecs)
    kb = len(arm_b_vecs)
    item_scores_a: dict[str, list[float]] = {}
    item_scores_b: dict[str, list[float]] = {}
    for d in datasets:
        n = len(arm_a_vecs[0][d])
        item_scores_a[d] = [sum(arm_a_vecs[s][d][i] for s in range(ka)) / ka for i in range(n)]
        item_scores_b[d] = [sum(arm_b_vecs[s][d][i] for s in range(kb)) / kb for i in range(n)]

    obs_a = statistics.mean(statistics.mean(item_scores_a[d]) for d in datasets) * 100.0
    obs_b = statistics.mean(statistics.mean(item_scores_b[d]) for d in datasets) * 100.0
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        ds_diffs = []
        for d in datasets:
            sa = item_scores_a[d]
            sb = item_scores_b[d]
            n = len(sa)
            s_diff = 0.0
            for _j in range(n):
                idx = rng.randrange(n)
                s_diff += sa[idx] - sb[idx]
            ds_diffs.append((s_diff / n) * 100.0)
        boots.append(sum(ds_diffs) / len(ds_diffs))
    boots.sort()
    return {
        "arm_a_k_seed_mean_percent": round(obs_a, 2),
        "arm_b_k_seed_mean_percent": round(obs_b, 2),
        "delta_pp": round(obs_a - obs_b, 2),
        "ci95_pp": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
    }


def main() -> int:
    api_key = load_api_key()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    gateway = ForgeGateway(api_key, RESULTS_DIR / "attempt_ledger.jsonl")

    train_by_ds = {ds: load_mce_dataset(ds, "train") for ds in MCE_DATASETS}
    val_by_ds = {ds: load_mce_dataset(ds, "val") for ds in MCE_DATASETS}
    test_by_ds = {ds: load_mce_dataset(ds, "test") for ds in MCE_DATASETS}
    finer_train = load_mce_dataset("FiNER", "train")
    finer_test = load_mce_dataset("FiNER", "test")
    b77_train, b77_test = load_banking77_splits()

    print("=== Phase 0: Shared validation baselines + live CES EvalTables ===", flush=True)
    base_classes = {"no_memory": NoMemory, "fewshot_5": FewShot5, "fewshot_all": FewShotAll}
    base_val_results: dict[str, dict[str, dict[str, Any]]] = {}
    base_ces_meta: dict[str, dict[str, Any]] = {}
    base_spans: dict[str, dict[str, Any]] = {}

    for bname, bcls in base_classes.items():
        base_val_results[bname] = {}
        for ds in MCE_DATASETS:
            prev_val = PREV_CES_DIR / "state" / "val" / f"{bname}__{ds}.json"
            dst_val = STATE_DIR / "base_val" / f"{bname}__{ds}.json"
            if prev_val.exists() and not dst_val.exists():
                dst_val.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(prev_val, dst_val)
            base_val_results[bname][ds] = evaluate_system_split(
                system_name=bname,
                cls=bcls,
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=val_by_ds[ds],
                split_name="val",
                gateway=gateway,
                cache_path=dst_val,
                concurrency=10,
                keep_text=True,
            )
        base_ces_meta[bname] = log_validation_ces_evaltable(
            api_key=api_key,
            system_name=bname,
            val_eval_by_ds=base_val_results[bname],
            ces_meta_cache_path=STATE_DIR / "base_ces_val" / f"{bname}.json",
        )
        base_spans[bname] = build_raw_agent_lens_spans(bname, base_val_results[bname])
        mv = statistics.mean(base_val_results[bname][ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
        print(f"  [baseline val] {bname}: {mv:.2f}%", flush=True)

    print("\n=== Phase 1: Running K=3 independent seeds x 2 arms (6 unconfounded trajectories) ===", flush=True)
    jobs = [(arm, seed) for seed in SEEDS for arm in ("scorecard_only", "ces_agent_lens")]
    traj_summaries: dict[tuple[str, int], dict[str, Any]] = {}
    # Run 2 trajectories concurrently (global solver semaphore caps total solver concurrency at 14)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        fut_map = {
            pool.submit(
                run_single_trajectory,
                arm=arm,
                seed=seed,
                api_key=api_key,
                gateway=gateway,
                base_val_results=base_val_results,
                base_ces_meta=base_ces_meta,
                base_spans=base_spans,
                train_by_ds=train_by_ds,
                val_by_ds=val_by_ds,
            ): (arm, seed)
            for arm, seed in jobs
        }
        for fut in concurrent.futures.as_completed(fut_map):
            key = fut_map[fut]
            traj_summaries[key] = fut.result()

    print("\n=== Phase 2: Frozen Held-Out Evaluations (MCE-412, FiNER-100, Blind Banking77-200) ===", flush=True)
    mce_evals: dict[str, dict[str, dict[str, Any]]] = {}
    finer_evals: dict[str, dict[str, Any]] = {}
    b77_evals: dict[str, dict[str, Any]] = {}

    for bname, bcls in base_classes.items():
        mce_evals[bname] = {}
        for ds in MCE_DATASETS:
            prev_t = PREV_CES_DIR / "state" / "mce_test" / f"{bname}__{ds}.json"
            dst_t = STATE_DIR / "mce_test" / f"{bname}__{ds}.json"
            if prev_t.exists() and not dst_t.exists():
                dst_t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(prev_t, dst_t)
            mce_evals[bname][ds] = evaluate_system_split(
                system_name=bname,
                cls=bcls,
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=test_by_ds[ds],
                split_name="mce_test",
                gateway=gateway,
                cache_path=dst_t,
                concurrency=12,
                keep_text=True,
            )
        prev_f = PREV_CES_DIR / "state" / "finer_test" / f"{bname}__FiNER.json"
        dst_f = STATE_DIR / "finer_test" / f"{bname}__FiNER.json"
        if prev_f.exists() and not dst_f.exists():
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prev_f, dst_f)
        finer_evals[bname] = evaluate_system_split(
            system_name=bname,
            cls=bcls,
            dataset="FiNER",
            train_examples=finer_train,
            eval_examples=finer_test,
            split_name="finer_test",
            gateway=gateway,
            cache_path=dst_f,
            concurrency=12,
            keep_text=True,
        )
        b77_evals[bname] = evaluate_system_split(
            system_name=bname,
            cls=bcls,
            dataset="Banking77",
            train_examples=b77_train,
            eval_examples=b77_test,
            split_name="b77_test",
            gateway=gateway,
            cache_path=STATE_DIR / "b77_test" / f"{bname}__Banking77.json",
            concurrency=12,
            keep_text=True,
        )
        print(
            f"  [baseline held-out] {bname}: MCE={statistics.mean(mce_evals[bname][d]['accuracy'] for d in MCE_DATASETS)*100:.2f}% | "
            f"FiNER={finer_evals[bname]['accuracy']*100:.2f}% | Banking77={b77_evals[bname]['accuracy']*100:.2f}%",
            flush=True,
        )

    def _eval_winner_heldout(arm_k: str, seed_k: int) -> tuple[str, dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
        win = traj_summaries[(arm_k, seed_k)]["precommitted_winner"]
        wname = win["system"]
        code = (PUBLIC_CANDIDATES_DIR / f"{wname}.py").read_text(encoding="utf-8")
        wcls = load_candidate_class(wname, code)
        w_mce: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as wpool:
            mfuts = {
                wpool.submit(
                    evaluate_system_split,
                    system_name=wname,
                    cls=wcls,
                    dataset=ds,
                    train_examples=train_by_ds[ds],
                    eval_examples=test_by_ds[ds],
                    split_name="mce_test",
                    gateway=gateway,
                    cache_path=STATE_DIR / "mce_test" / f"{wname}__{ds}.json",
                    concurrency=14,
                    keep_text=True,
                ): ds
                for ds in MCE_DATASETS
            }
            ffut = wpool.submit(
                evaluate_system_split,
                system_name=wname,
                cls=wcls,
                dataset="FiNER",
                train_examples=finer_train,
                eval_examples=finer_test,
                split_name="finer_test",
                gateway=gateway,
                cache_path=STATE_DIR / "finer_test" / f"{wname}__FiNER.json",
                concurrency=14,
                keep_text=True,
            )
            bfut = wpool.submit(
                evaluate_system_split,
                system_name=wname,
                cls=wcls,
                dataset="Banking77",
                train_examples=b77_train,
                eval_examples=b77_test,
                split_name="b77_test",
                gateway=gateway,
                cache_path=STATE_DIR / "b77_test" / f"{wname}__Banking77.json",
                concurrency=14,
                keep_text=True,
            )
            for mf in concurrent.futures.as_completed(mfuts):
                w_mce[mfuts[mf]] = mf.result()
            w_fin = ffut.result()
            w_b77 = bfut.result()
        print(
            f"  [FROZEN WINNER | {arm_k} s{seed_k}: {wname}] "
            f"MCE={statistics.mean(w_mce[d]['accuracy'] for d in MCE_DATASETS)*100:.2f}% "
            f"({ {d: round(w_mce[d]['accuracy']*100, 2) for d in MCE_DATASETS} }) | "
            f"FiNER={w_fin['accuracy']*100:.2f}% | "
            f"Banking77={w_b77['accuracy']*100:.2f}%",
            flush=True,
        )
        return wname, w_mce, w_fin, w_b77

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as hpool:
        hfuts = [hpool.submit(_eval_winner_heldout, arm, seed) for arm in ("scorecard_only", "ces_agent_lens") for seed in SEEDS]
        for hf in concurrent.futures.as_completed(hfuts):
            wname, w_mce, w_fin, w_b77 = hf.result()
            mce_evals[wname] = w_mce
            finer_evals[wname] = w_fin
            b77_evals[wname] = w_b77

    # Deduplicated MCE-411 check (removing any exact raw_question overlap with val)
    val_qs = {
        ds: {(x.get("raw_question") or x["input"]).strip() for x in val_by_ds[ds]}
        for ds in MCE_DATASETS
    }
    dedup_keep_idx = {
        ds: [
            i
            for i, x in enumerate(test_by_ds[ds])
            if (x.get("raw_question") or x["input"]).strip() not in val_qs[ds]
        ]
        for ds in MCE_DATASETS
    }

    def _mce_vec(sname: str, dedup: bool = False) -> dict[str, list[int]]:
        out = {}
        for ds in MCE_DATASETS:
            rows = mce_evals[sname][ds]["rows"]
            if dedup:
                keep = set(dedup_keep_idx[ds])
                out[ds] = [int(rows[i]["correct"]) for i in range(len(rows)) if i in keep]
            else:
                out[ds] = [int(r["correct"]) for r in rows]
        return out

    def _single_vec(ev_map: dict[str, dict[str, Any]], sname: str, ds_key: str) -> dict[str, list[int]]:
        return {ds_key: [int(r["correct"]) for r in ev_map[sname]["rows"]]}

    score_winners = [traj_summaries[("scorecard_only", s)]["precommitted_winner"]["system"] for s in SEEDS]
    ces_winners = [traj_summaries[("ces_agent_lens", s)]["precommitted_winner"]["system"] for s in SEEDS]

    def _arm_seed_table(arm_name: str, wnames: list[str]) -> list[dict[str, Any]]:
        rows = []
        for s, wn in zip(SEEDS, wnames):
            rows.append(
                {
                    "seed": s,
                    "winner": wn,
                    "val_macro_percent": traj_summaries[(arm_name, s)]["precommitted_winner"]["val_macro_percent"],
                    "mce_412_macro_percent": round(
                        statistics.mean(mce_evals[wn][d]["accuracy"] for d in MCE_DATASETS) * 100.0, 2
                    ),
                    "mce_411_dedup_macro_percent": round(
                        statistics.mean(
                            sum(_mce_vec(wn, dedup=True)[d]) / len(_mce_vec(wn, dedup=True)[d])
                            for d in MCE_DATASETS
                        )
                        * 100.0,
                        2,
                    ),
                    "mce_by_dataset_percent": {
                        d: round(mce_evals[wn][d]["accuracy"] * 100.0, 2) for d in MCE_DATASETS
                    },
                    "mce_mean_prompt_chars": round(
                        statistics.mean(mce_evals[wn][d]["mean_prompt_chars"] for d in MCE_DATASETS), 1
                    ),
                    "mce_cost_usd": round(sum(mce_evals[wn][d]["total_cost_usd"] for d in MCE_DATASETS), 4),
                    "finer_100_percent": round(finer_evals[wn]["accuracy"] * 100.0, 2),
                    "finer_mean_prompt_chars": finer_evals[wn]["mean_prompt_chars"],
                    "finer_cost_usd": round(finer_evals[wn]["total_cost_usd"], 4),
                    "banking77_200_percent": round(b77_evals[wn]["accuracy"] * 100.0, 2),
                    "banking77_mean_prompt_chars": b77_evals[wn]["mean_prompt_chars"],
                    "banking77_cost_usd": round(b77_evals[wn]["total_cost_usd"], 4),
                }
            )
        return rows

    score_table = _arm_seed_table("scorecard_only", score_winners)
    ces_table = _arm_seed_table("ces_agent_lens", ces_winners)

    summary = {
        "schema": "mh-clean-ab-multiseed-20261216-v1",
        "completed_utc": utc_now(),
        "contract_sha256": hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
        "split_overlap_audit": {
            ds: {
                "n_train": len(train_by_ds[ds]),
                "n_val": len(val_by_ds[ds]),
                "n_test": len(test_by_ds[ds]),
                "train_test_overlap": len(
                    {(x.get("raw_question") or x["input"]).strip() for x in train_by_ds[ds]}
                    & {(x.get("raw_question") or x["input"]).strip() for x in test_by_ds[ds]}
                ),
                "val_test_overlap": len(test_by_ds[ds]) - len(dedup_keep_idx[ds]),
            }
            for ds in MCE_DATASETS
        }
        | {
            "FiNER": {
                "n_train": len(finer_train),
                "n_test": len(finer_test),
                "train_test_overlap": len(
                    {x["raw_question"].strip() for x in finer_train}
                    & {x["raw_question"].strip() for x in finer_test}
                ),
            },
            "Banking77": {
                "n_train": len(b77_train),
                "n_test": len(b77_test),
                "train_test_overlap": len(
                    {x["raw_question"].strip() for x in b77_train}
                    & {x["raw_question"].strip() for x in b77_test}
                ),
            },
        },
        "baselines": {
            bname: {
                "val_macro_percent": round(
                    statistics.mean(base_val_results[bname][d]["accuracy"] for d in MCE_DATASETS) * 100.0, 2
                ),
                "mce_412_macro_percent": round(
                    statistics.mean(mce_evals[bname][d]["accuracy"] for d in MCE_DATASETS) * 100.0, 2
                ),
                "mce_by_dataset_percent": {
                    d: round(mce_evals[bname][d]["accuracy"] * 100.0, 2) for d in MCE_DATASETS
                },
                "finer_100_percent": round(finer_evals[bname]["accuracy"] * 100.0, 2),
                "banking77_200_percent": round(b77_evals[bname]["accuracy"] * 100.0, 2),
                "banking77_mean_prompt_chars": b77_evals[bname]["mean_prompt_chars"],
            }
            for bname in ("no_memory", "fewshot_5", "fewshot_all")
        },
        "arms": {
            "scorecard_only": {
                "seeds": score_table,
                "k3_mean_val_percent": round(statistics.mean(r["val_macro_percent"] for r in score_table), 2),
                "k3_sd_val_percent": round(statistics.stdev(r["val_macro_percent"] for r in score_table), 2),
                "k3_mean_mce_412_percent": round(statistics.mean(r["mce_412_macro_percent"] for r in score_table), 2),
                "k3_sd_mce_412_percent": round(statistics.stdev(r["mce_412_macro_percent"] for r in score_table), 2),
                "k3_mean_mce_411_dedup_percent": round(
                    statistics.mean(r["mce_411_dedup_macro_percent"] for r in score_table), 2
                ),
                "k3_mean_finer_100_percent": round(statistics.mean(r["finer_100_percent"] for r in score_table), 2),
                "k3_sd_finer_100_percent": round(statistics.stdev(r["finer_100_percent"] for r in score_table), 2),
                "k3_mean_banking77_200_percent": round(
                    statistics.mean(r["banking77_200_percent"] for r in score_table), 2
                ),
                "k3_sd_banking77_200_percent": round(
                    statistics.stdev(r["banking77_200_percent"] for r in score_table), 2
                ),
            },
            "ces_agent_lens": {
                "seeds": ces_table,
                "k3_mean_val_percent": round(statistics.mean(r["val_macro_percent"] for r in ces_table), 2),
                "k3_sd_val_percent": round(statistics.stdev(r["val_macro_percent"] for r in ces_table), 2),
                "k3_mean_mce_412_percent": round(statistics.mean(r["mce_412_macro_percent"] for r in ces_table), 2),
                "k3_sd_mce_412_percent": round(statistics.stdev(r["mce_412_macro_percent"] for r in ces_table), 2),
                "k3_mean_mce_411_dedup_percent": round(
                    statistics.mean(r["mce_411_dedup_macro_percent"] for r in ces_table), 2
                ),
                "k3_mean_finer_100_percent": round(statistics.mean(r["finer_100_percent"] for r in ces_table), 2),
                "k3_sd_finer_100_percent": round(statistics.stdev(r["finer_100_percent"] for r in ces_table), 2),
                "k3_mean_banking77_200_percent": round(
                    statistics.mean(r["banking77_200_percent"] for r in ces_table), 2
                ),
                "k3_sd_banking77_200_percent": round(
                    statistics.stdev(r["banking77_200_percent"] for r in ces_table), 2
                ),
            },
        },
        "k3_paired_comparisons": {
            "mce_412_ces_minus_scorecard": paired_seed_averaged_bootstrap_ci(
                [_mce_vec(w) for w in ces_winners], [_mce_vec(w) for w in score_winners]
            ),
            "mce_411_dedup_ces_minus_scorecard": paired_seed_averaged_bootstrap_ci(
                [_mce_vec(w, dedup=True) for w in ces_winners],
                [_mce_vec(w, dedup=True) for w in score_winners],
            ),
            "mce_412_ces_minus_fewshot_all": paired_seed_averaged_bootstrap_ci(
                [_mce_vec(w) for w in ces_winners], [_mce_vec("fewshot_all")]
            ),
            "mce_412_scorecard_minus_fewshot_all": paired_seed_averaged_bootstrap_ci(
                [_mce_vec(w) for w in score_winners], [_mce_vec("fewshot_all")]
            ),
            "finer_100_ces_minus_scorecard": paired_seed_averaged_bootstrap_ci(
                [_single_vec(finer_evals, w, "FiNER") for w in ces_winners],
                [_single_vec(finer_evals, w, "FiNER") for w in score_winners],
            ),
            "finer_100_ces_minus_fewshot_all": paired_seed_averaged_bootstrap_ci(
                [_single_vec(finer_evals, w, "FiNER") for w in ces_winners],
                [_single_vec(finer_evals, "fewshot_all", "FiNER")],
            ),
            "banking77_200_ces_minus_scorecard": paired_seed_averaged_bootstrap_ci(
                [_single_vec(b77_evals, w, "Banking77") for w in ces_winners],
                [_single_vec(b77_evals, w, "Banking77") for w in score_winners],
            ),
            "banking77_200_ces_minus_fewshot_all": paired_seed_averaged_bootstrap_ci(
                [_single_vec(b77_evals, w, "Banking77") for w in ces_winners],
                [_single_vec(b77_evals, "fewshot_all", "Banking77")],
            ),
            "banking77_200_fewshot_all_minus_fewshot_5": paired_bootstrap_ci(
                _single_vec(b77_evals, "fewshot_all", "Banking77"),
                _single_vec(b77_evals, "fewshot_5", "Banking77"),
            ),
        },
        "trajectories": {f"{arm}_seed{s}": traj_summaries[(arm, s)] for arm, s in jobs},
    }

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== COMPLETED CLEAN UNCONFOUNDED MULTI-SEED STUDY ===", flush=True)
    print(json.dumps(summary["k3_paired_comparisons"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
