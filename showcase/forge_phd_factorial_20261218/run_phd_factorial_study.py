#!/usr/bin/env python3
"""Pre-registered PhD-level 4-arm K=6 factorial + 18-module paired BudgetBackfillWrapper
extension of Stanford's Meta-Harness text-classification benchmark.

Arms (K=6 independent outer-loop seeds each = 24 trajectories, 144 validated candidates):
  1. `scorecard_only`          : scalar per-dataset validation accuracy only (Seeds 1-3 reused
                                 verbatim from forge_clean_ab_20261216 + Seeds 4-6 new)
  2. `evaltables_only`         : scorecard + CoreWeave Evaluations row-level diffs ONLY
                                 (Seeds 1-6 new; unbundles EvalTables from Agent Lens)
  3. `ces_agent_lens`          : scorecard + EvalTables diffs + Agent Lens solver span stats
                                 (Seeds 1-3 reused verbatim from forge_clean_ab_20261216 + Seeds 4-6 new)
  4. `ces_lens_backfill_rule`  : identical to `ces_agent_lens` + ONE single budget-backfill
                                 hard invariant (no non-ASCII/regex/label-count hints; Seeds 1-6 new)

Paired Mechanistic Causal Intervention (N=18 frozen unhinted winners):
  - Wraps every frozen winning module from the 3 unhinted arms (6 scorecard + 6 evaltables +
    6 ces_agent_lens) unchanged inside `BudgetBackfillWrapper`: preserves the module's exact
    retrieved examples and appends unused training examples (prioritizing uncovered labels,
    skipping oversized items) up to `MAX_INJECTED_CHARS = 29850`.
  - Evaluates paired (Raw vs. Wrapped) at temperature=0.0 on MCE-412, FiNER-100, Banking77-200.
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import hashlib
import importlib.util
import json
import os
import random
import re
import shlex
import shutil
import statistics
import sys
import threading
import time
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

# Load shared helpers from the frozen clean multi-seed study so loaders/evaluators/AST gates are 100% identical
CLEAN_AB_DIR = REPO_ROOT / "showcase" / "forge_clean_ab_20261216"
PREV_CES_DIR = REPO_ROOT / "showcase" / "forge_ces_trace_20261216"
_spec = importlib.util.spec_from_file_location("rcms", CLEAN_AB_DIR / "run_clean_multiseed_study.py")
assert _spec and _spec.loader
rcms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rcms)

from text_classification.agents.fewshot_all import FewShotAll  # noqa: E402
from text_classification.agents.fewshot_memory import FewShotMemory, _seed_for_input  # noqa: E402
from text_classification.agents.no_memory import NoMemory  # noqa: E402
from text_classification.data.loaders import load_mce_dataset  # noqa: E402
from text_classification.llm import LLMCallable  # noqa: E402
from text_classification.memory_system import MemorySystem  # noqa: E402

HERE = Path(__file__).resolve().parent
STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
PUBLIC_CANDIDATES_DIR = HERE / "candidates"
CONTRACT_PATH = HERE / "research_contract.json"

SEEDS = (1, 2, 3, 4, 5, 6)
ROUNDS = (1, 2)
ARMS = (
    "scorecard_only",
    "evaltables_only",
    "ces_agent_lens",
    "ces_lens_backfill_rule",
)
UNHINTED_ARMS = ("scorecard_only", "evaltables_only", "ces_agent_lens")
MCE_DATASETS = rcms.MCE_DATASETS
ANON_DATASET_MAP = rcms.ANON_DATASET_MAP

BACKFILL_RULE_LINE = (
    "   - Context-budget backfill: after ranking retrieved examples for `predict(input)`, "
    "fill any remaining unused character budget up toward `MAX_CHARS = 30000` with additional "
    "training examples (prioritizing labels not yet represented in the prompt), skipping "
    "individual oversized examples that do not fit rather than terminating early."
)


def build_factorial_proposer_prompt(arm: str) -> str:
    if arm == "scorecard_only":
        instr = (
            "First call `read_search_state` to review the reference `FewShotMemory` implementation "
            "and validation accuracy scores across `Dataset_1`, `Dataset_2`, and `Dataset_3`."
        )
        return rcms.SHARED_PROPOSER_PROMPT_TEMPLATE.format(inspection_instruction=instr)
    if arm == "evaltables_only":
        instr = (
            "First call `read_search_state` and `inspect_ces_eval_diff` on existing systems "
            "(such as `fewshot_all` and prior candidates) to review the reference `FewShotMemory` "
            "implementation and validation row diffs across `Dataset_1`, `Dataset_2`, and `Dataset_3`."
        )
        return rcms.SHARED_PROPOSER_PROMPT_TEMPLATE.format(inspection_instruction=instr)
    if arm == "ces_agent_lens":
        instr = (
            "First call `read_search_state`, `inspect_ces_eval_diff`, and `inspect_agent_lens_spans` "
            "on existing systems (such as `fewshot_all` and prior candidates) to review the reference "
            "`FewShotMemory` implementation, validation row diffs, and solver span metrics across "
            "`Dataset_1`, `Dataset_2`, and `Dataset_3`."
        )
        return rcms.SHARED_PROPOSER_PROMPT_TEMPLATE.format(inspection_instruction=instr)
    if arm == "ces_lens_backfill_rule":
        instr = (
            "First call `read_search_state`, `inspect_ces_eval_diff`, and `inspect_agent_lens_spans` "
            "on existing systems (such as `fewshot_all` and prior candidates) to review the reference "
            "`FewShotMemory` implementation, validation row diffs, and solver span metrics across "
            "`Dataset_1`, `Dataset_2`, and `Dataset_3`."
        )
        base = rcms.SHARED_PROPOSER_PROMPT_TEMPLATE.format(inspection_instruction=instr)
        anchor = "   - Preserve cold-start safety (`predict` must work even if `learn_from_batch` has not been called)."
        assert anchor in base
        return base.replace(anchor, anchor + "\n" + BACKFILL_RULE_LINE)
    raise ValueError(f"Unknown arm: {arm}")


def load_api_key_any() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    for p in [
        os.environ.get("WANDB_ENV_FILE", ""),
        str(Path.home() / "Documents/common_tools/.env"),
        str(Path.home() / ".env"),
    ]:
        if p and Path(p).exists():
            for line in Path(p).read_text().splitlines():
                name, sep, raw = line.strip().removeprefix("export ").partition("=")
                if sep and name.strip() == "WANDB_API_KEY":
                    tokens = shlex.split(raw, comments=True)
                    if len(tokens) == 1:
                        return tokens[0]
    raise RuntimeError("WANDB_API_KEY not found.")


class PacedForgeGateway:
    """Rate-limit-friendly gateway wrapping CoreWeave Forge Inference with smooth request pacing."""

    def __init__(self, api_key: str, ledger_path: Path, max_solver_conc: int = 12, min_gap_s: float = 0.14):
        self._key = api_key
        self._ledger_path = ledger_path
        self._ledger_lock = threading.Lock()
        self._pace_lock = threading.Lock()
        self._rl_lock = threading.Lock()
        self._rl_until = 0.0
        self._next_slot = 0.0
        self._min_gap_s = min_gap_s
        self._solver_sem = threading.Semaphore(max_solver_conc)
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._stats = collections.Counter()

    def _record_attempt(self, row: dict[str, Any]) -> None:
        with self._ledger_lock:
            self._stats[row["status"]] += 1
            with self._ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _wait_pace(self) -> None:
        with self._pace_lock:
            now = time.monotonic()
            with self._rl_lock:
                floor = max(now, self._rl_until)
            slot = max(floor, self._next_slot)
            sleep_s = max(0.0, slot - now)
            self._next_slot = slot + self._min_gap_s
        if sleep_s > 0:
            time.sleep(sleep_s)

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
        backoffs = [3.0, 6.0, 10.0, 15.0, 22.0, 32.0, 45.0, 60.0, 75.0, 90.0]
        last_err = None
        use_sem = model == rcms.SOLVER_MODEL
        err_retries = 0
        rl_retries = 0

        for attempt_idx in range(40):
            started_utc = rcms.utc_now()
            req = urllib.request.Request(
                rcms.FORGE_BASE_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    "OpenAI-Project": rcms.OPENAI_PROJECT,
                    "User-Agent": "mhforge-phd-factorial-20261218/1.0",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                if use_sem:
                    with self._solver_sem:
                        self._wait_pace()
                        t0 = time.perf_counter()
                        with urllib.request.urlopen(req, timeout=240) as resp:
                            raw_bytes = resp.read()
                else:
                    self._wait_pace()
                    t0 = time.perf_counter()
                    with urllib.request.urlopen(req, timeout=240) as resp:
                        raw_bytes = resp.read()

                elapsed = time.perf_counter() - t0
                ended_utc = rcms.utc_now()
                data = json.loads(raw_bytes.decode("utf-8"))
                usage = data.get("usage") or {}
                in_tok = usage.get("prompt_tokens")
                out_tok = usage.get("completion_tokens")
                cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                reas_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if model == rcms.SOLVER_MODEL:
                    in_rate, out_rate = rcms.SOLVER_INPUT_USD_PER_M, rcms.SOLVER_OUTPUT_USD_PER_M
                else:
                    in_rate, out_rate = rcms.PROPOSER_INPUT_USD_PER_M, rcms.PROPOSER_OUTPUT_USD_PER_M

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
                ended_utc = rcms.utc_now()
                code = getattr(exc, "code", None)
                err_body = ""
                retry_after = None
                if isinstance(exc, urllib.error.HTTPError):
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    if ra:
                        try:
                            retry_after = float(ra)
                        except ValueError:
                            retry_after = None
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:300]
                    except Exception:  # noqa: BLE001
                        err_body = ""
                is_4xx_reject = isinstance(code, int) and 400 <= code < 500 and code != 429
                is_rate_limit = code == 429
                if is_rate_limit:
                    pause = max(3.0, min(retry_after or 6.0, 20.0))
                    with self._rl_lock:
                        self._rl_until = max(self._rl_until, time.monotonic() + pause)
                    with self._pace_lock:
                        self._next_slot = max(self._next_slot, time.monotonic() + pause)
                est_in = sum(len(json.dumps(m)) for m in messages) // 3
                in_rate = rcms.SOLVER_INPUT_USD_PER_M if model == rcms.SOLVER_MODEL else rcms.PROPOSER_INPUT_USD_PER_M
                out_rate = rcms.SOLVER_OUTPUT_USD_PER_M if model == rcms.SOLVER_MODEL else rcms.PROPOSER_OUTPUT_USD_PER_M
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
                if not is_4xx_reject:
                    if is_rate_limit and rl_retries < 32:
                        wait_s = max(backoffs[min(rl_retries, len(backoffs) - 1)], retry_after or 0.0) + random.uniform(0.2, 1.5)
                        rl_retries += 1
                        time.sleep(wait_s)
                        continue
                    if not is_rate_limit and err_retries < len(backoffs):
                        wait_s = backoffs[err_retries] + random.uniform(0.2, 1.5)
                        err_retries += 1
                        time.sleep(wait_s)
                        continue
                break
        raise RuntimeError(f"Forge chat failed for {call_tag}: {last_err}")


def make_backfill_wrapper_class(inner_cls: type[MemorySystem], max_injected_chars: int = 29850) -> type[MemorySystem]:
    """Deterministic, domain-agnostic paired causal intervention wrapper.

    Preserves `inner_cls`'s exact prompt, retrieval ranking, and answer parsing verbatim,
    and appends unused training examples (prioritizing labels not yet represented in the
    prompt, then round-robin across all labels, skipping oversized items rather than
    breaking early) until `len(prompt) - len(input) <= max_injected_chars`.
    """

    class BudgetBackfillWrapper(MemorySystem):
        def __init__(self, llm: LLMCallable):
            super().__init__(llm)
            self._inner_cls = inner_cls
            self._inner = inner_cls(self._intercept_llm)
            self._pool: list[dict[str, str]] = []
            self._current_input: str = ""

        def _intercept_llm(self, prompt: str) -> str:
            inp = self._current_input
            injected_now = max(0, len(prompt) - len(inp))
            budget_rem = max_injected_chars - injected_now
            if budget_rem <= 80 or not self._pool:
                return self.call_llm(prompt)

            ex_part = prompt.replace(inp, "") if inp and inp in prompt else prompt
            rng = random.Random(_seed_for_input(inp))

            # Group unused training examples by label
            by_label: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
            for ex in self._pool:
                q_sig = ex["q"][:120]
                if q_sig and q_sig in ex_part:
                    continue
                by_label[ex["a"]].append(ex)

            if not by_label:
                return self.call_llm(prompt)

            uncovered_labels = [lbl for lbl in by_label if lbl not in ex_part]
            covered_labels = [lbl for lbl in by_label if lbl in ex_part]
            rng.shuffle(uncovered_labels)
            rng.shuffle(covered_labels)
            for lbl in by_label:
                rng.shuffle(by_label[lbl])

            header = "\n\nAdditional labeled examples for broader class coverage:\n"
            if len(header) >= budget_rem:
                return self.call_llm(prompt)

            added_blocks: list[str] = []
            used_chars = len(header)

            def _try_pop_from_label(lbl: str) -> bool:
                nonlocal used_chars
                cand_list = by_label.get(lbl)
                if not cand_list:
                    return False
                # Scan for first example under this label that fits remaining budget
                for i, ex in enumerate(cand_list):
                    blk = f"Q: {ex['q']}\nA: {ex['a']}\n\n"
                    if used_chars + len(blk) <= budget_rem:
                        added_blocks.append(blk)
                        used_chars += len(blk)
                        cand_list.pop(i)
                        return True
                return False

            # Phase 1: one example per uncovered label first
            for lbl in uncovered_labels:
                _try_pop_from_label(lbl)

            # Phase 2: round-robin across all labels (uncovered first, then covered) until no example fits
            rr_order = uncovered_labels + covered_labels
            while True:
                progressed = False
                for lbl in rr_order:
                    if by_label[lbl] and _try_pop_from_label(lbl):
                        progressed = True
                if not progressed:
                    break

            if not added_blocks:
                return self.call_llm(prompt)

            addon = header + "".join(added_blocks).rstrip() + "\n"
            # Insert cleanly right before **Problem:** or before inp
            marker = "\n\n**Problem:**"
            if marker in prompt:
                idx = prompt.rfind(marker)
                aug_prompt = prompt[:idx] + addon + prompt[idx:]
            elif inp and inp in prompt:
                idx = prompt.rfind(inp)
                aug_prompt = prompt[:idx] + addon + "\n" + prompt[idx:]
            else:
                aug_prompt = prompt + addon
            return self.call_llm(aug_prompt)

        def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
            self._inner.learn_from_batch(batch_results)
            self._pool = [
                {
                    "q": str(r.get("raw_question") or r.get("input") or ""),
                    "a": str(r.get("ground_truth") or ""),
                }
                for r in batch_results
            ]

        def predict(self, input: str) -> tuple[str, dict[str, Any]]:
            self._current_input = input
            return self._inner.predict(input)

        def get_context_length(self) -> int:
            return min(30000, max(self._inner.get_context_length(), max_injected_chars))

        def get_state(self) -> str:
            return json.dumps(
                {"inner": self._inner.get_state(), "pool": self._pool},
                ensure_ascii=False,
            )

        def set_state(self, state: str) -> None:
            obj = json.loads(state)
            self._inner.set_state(obj["inner"])
            self._pool = obj["pool"]

    return BudgetBackfillWrapper


def verify_candidate_with_timeout(
    *,
    name: str,
    code: str,
    train_by_ds: dict[str, list[dict[str, Any]]],
    val_by_ds: dict[str, list[dict[str, Any]]],
    timeout_s: int = 25,
) -> dict[str, Any]:
    import subprocess
    import tempfile

    payload = {"name": name, "code": code, "train_by_ds": train_by_ds, "val_by_ds": val_by_ds}
    helper = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(CLEAN_AB_DIR)!r})\n"
        "import run_clean_multiseed_study as rcms\n"
        "data = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "try:\n"
        "    out = rcms.verify_and_prototype_candidate(data['name'], data['code'], data['train_by_ds'], data['val_by_ds'])\n"
        "except Exception as exc:\n"
        "    out = {'valid': False, 'error': f'{type(exc).__name__}: {exc}'}\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True, encoding="utf-8") as tf:
        json.dump(payload, tf, ensure_ascii=False)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", helper, tf.name],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "valid": False,
                "error": f"TimeoutError: candidate execution exceeded {timeout_s}s (likely infinite loop in learn_from_batch or predict).",
            }
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                return json.loads(ln)
            except Exception:  # noqa: BLE001
                pass
    err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-300:]
    return {"valid": False, "error": f"SubprocessError: {err}"}


def run_factorial_proposer_round(
    *,
    arm: str,
    seed: int,
    round_idx: int,
    api_key: str,
    gateway: PacedForgeGateway,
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

    has_ces = arm in ("evaltables_only", "ces_agent_lens", "ces_lens_backfill_rule")
    has_lens = arm in ("ces_agent_lens", "ces_lens_backfill_rule")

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
    if has_ces:
        tools.append(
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
            }
        )
    if has_lens:
        tools.append(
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
            }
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
                            "candidate_name": {"type": "string", "description": "snake_case module identifier"},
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
        {"role": "system", "content": build_factorial_proposer_prompt(arm)},
        {"role": "user", "content": user_msg},
    ]

    public_scorecard_rows = [
        {
            "system": r["system"],
            "round": r["round"],
            "val_macro_percent": r["val_macro_percent"],
            "val_by_dataset": r["val_by_dataset"],
        }
        for r in evolution_rows
    ]

    prefix_map = {
        "scorecard_only": "score",
        "evaltables_only": "evalt",
        "ces_agent_lens": "ces_a",
        "ces_lens_backfill_rule": "rule_b",
    }

    for turn_idx in range(1, 22):
        res = gateway.chat(
            model=rcms.PROPOSER_MODEL,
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
                    elif fn_name == "inspect_ces_eval_diff" and has_ces:
                        sname = str(args.get("system_name") or "")
                        ref_name = str(args.get("reference_system") or "fewshot_all")
                        if sname not in ces_meta_lookup:
                            tool_out = {"error": f"Unknown system {sname!r}. Available: {list(ces_meta_lookup.keys())}"}
                        elif ref_name not in ces_meta_lookup:
                            tool_out = {"error": f"Unknown reference {ref_name!r}. Available: {list(ces_meta_lookup.keys())}"}
                        else:
                            ckey = (sname, ref_name)
                            if ckey not in diff_cache:
                                diff_cache[ckey] = rcms.build_raw_ces_eval_diff(
                                    api_key=api_key,
                                    candidate_meta=ces_meta_lookup[sname],
                                    reference_meta=ces_meta_lookup[ref_name],
                                )
                            tool_out = diff_cache[ckey]
                    elif fn_name == "inspect_agent_lens_spans" and has_lens:
                        sname = str(args.get("system_name") or "")
                        if sname not in span_lookup:
                            tool_out = {"error": f"Unknown system {sname!r}. Available: {list(span_lookup.keys())}"}
                        else:
                            tool_out = span_lookup[sname]
                    elif fn_name == "prototype_candidate":
                        raw_cname = re.sub(r"[^a-z0-9_]+", "_", str(args.get("candidate_name") or "").lower()).strip("_")
                        code = str(args.get("code") or "")
                        if not raw_cname or not code:
                            tool_out = {"valid": False, "error": "candidate_name and code are required."}
                        else:
                            pref = prefix_map[arm]
                            full_name = f"{pref}_s{seed}_r{round_idx}_{raw_cname}"[:48]
                            check = verify_candidate_with_timeout(
                                name=full_name,
                                code=code,
                                train_by_ds=train_by_ds,
                                val_by_ds=val_by_ds,
                                timeout_s=25,
                            )
                            if check["valid"]:
                                sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
                                if any(v["code_sha256"] == sha for v in validated_store.values()):
                                    tool_out = {
                                        "valid": False,
                                        "error": "Duplicate module source already validated in this round; write a distinct mechanism.",
                                    }
                                else:
                                    validated_store[raw_cname] = {
                                        "name": full_name,
                                        "raw_name": raw_cname,
                                        "code": code,
                                        "code_sha256": sha,
                                    }
                                    (cand_dir / f"{full_name}.py").write_text(code, encoding="utf-8")
                                    (PUBLIC_CANDIDATES_DIR / f"{full_name}.py").write_text(code, encoding="utf-8")
                                    tool_out = {
                                        "valid": True,
                                        "candidate_name": raw_cname,
                                        "validated_count": len(validated_store),
                                        "validated_names": list(validated_store.keys()),
                                    }
                            else:
                                tool_out = check
                    elif fn_name == "submit_iteration_candidates":
                        cnames = [
                            re.sub(r"[^a-z0-9_]+", "_", str(x).lower()).strip("_")
                            for x in (args.get("candidate_names") or [])
                        ]
                        missing = [x for x in cnames if x not in validated_store]
                        if len(cnames) != 3 or len(set(cnames)) != 3 or missing:
                            tool_out = {
                                "accepted": False,
                                "error": f"Must submit 3 distinct validated candidate names. Missing={missing}, available={list(validated_store.keys())}",
                            }
                        else:
                            submitted = [validated_store[x] for x in cnames]
                            tool_out = {"accepted": True, "submitted": [x["name"] for x in submitted]}
                    else:
                        tool_out = {"error": f"Unknown or disallowed tool {fn_name!r} for arm {arm!r}"}
                except Exception as exc:  # noqa: BLE001
                    tool_out = {"error": f"{type(exc).__name__}: {exc}"}

            span_events.append(
                {
                    "turn": turn_idx,
                    "tool_name": fn_name,
                    "tool_args": args,
                    "tool_latency_s": round(time.perf_counter() - t_tool0, 4),
                    "tool_output_keys": list(tool_out.keys()) if isinstance(tool_out, dict) else [],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"tc_{turn_idx}",
                    "name": fn_name,
                    "content": json.dumps(tool_out, ensure_ascii=False)[:24000],
                }
            )

        if submitted:
            break

    if len(submitted) != 3:
        if len(validated_store) >= 3:
            submitted = list(validated_store.values())[:3]
        else:
            raise RuntimeError(
                f"Proposer {arm} seed={seed} round={round_idx} ended with only {len(validated_store)} valid candidates."
            )

    tool_seq = [e["tool_name"] for e in span_events if "tool_name" in e]
    out = {
        "arm": arm,
        "seed": seed,
        "round": round_idx,
        "submitted": submitted,
        "tool_sequence": tool_seq,
        "used_ces_eval_diff": "inspect_ces_eval_diff" in tool_seq,
        "used_agent_lens_spans": "inspect_agent_lens_spans" in tool_seq,
        "proposer_turns": sum(1 for e in span_events if "attempt_record" in e),
        "proposer_cost_usd": round(
            sum(e["attempt_record"]["cost_usd"] for e in span_events if "attempt_record" in e), 6
        ),
        "messages": messages,
    }
    session_cache.parent.mkdir(parents=True, exist_ok=True)
    session_cache.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_factorial_trajectory(
    *,
    arm: str,
    seed: int,
    api_key: str,
    gateway: PacedForgeGateway,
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

    has_ces = arm in ("evaltables_only", "ces_agent_lens", "ces_lens_backfill_rule")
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
    round_meta: list[dict[str, Any]] = []
    for r_idx in ROUNDS:
        print(f"  [{arm:22s} | seed={seed} | round={r_idx}] running GLM-5.3 proposer...", flush=True)
        prop = run_factorial_proposer_round(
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
        round_meta.append(
            {
                "round": r_idx,
                "tool_sequence": prop["tool_sequence"],
                "used_ces_eval_diff": prop["used_ces_eval_diff"],
                "used_agent_lens_spans": prop["used_agent_lens_spans"],
                "proposer_turns": prop["proposer_turns"],
                "proposer_cost_usd": prop["proposer_cost_usd"],
            }
        )
        sub_classes = {sub["name"]: rcms.load_candidate_class(sub["name"], sub["code"]) for sub in prop["submitted"]}
        c_val_all: dict[str, dict[str, dict[str, Any]]] = {sub["name"]: {} for sub in prop["submitted"]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as val_pool:
            vfuts = {
                val_pool.submit(
                    rcms.evaluate_system_split,
                    system_name=sub["name"],
                    cls=sub_classes[sub["name"]],
                    dataset=ds,
                    train_examples=train_by_ds[ds],
                    eval_examples=val_by_ds[ds],
                    split_name="val",
                    gateway=gateway,
                    cache_path=traj_dir / "val" / f"{sub['name']}__{ds}.json",
                    concurrency=6,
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
            if has_ces:
                ces_meta_lookup[cname] = rcms.log_validation_ces_evaltable(
                    api_key=api_key,
                    system_name=cname,
                    val_eval_by_ds=c_val,
                    ces_meta_cache_path=traj_dir / "ces_val" / f"{cname}.json",
                )
            span_lookup[cname] = rcms.build_raw_agent_lens_spans(cname, c_val)
            macro_v = statistics.mean(c_val[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
            mean_ch = statistics.mean(c_val[ds]["mean_prompt_chars"] for ds in MCE_DATASETS)
            row = {
                "system": cname,
                "raw_name": sub["raw_name"],
                "round": r_idx,
                "code_sha256": sub["code_sha256"],
                "val_macro_percent": round(macro_v, 2),
                "val_by_dataset": {
                    ANON_DATASET_MAP[ds]: round(c_val[ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS
                },
                "val_by_real_dataset": {ds: round(c_val[ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS},
                "mean_prompt_chars": round(mean_ch, 1),
            }
            evolution_rows.append(row)
            candidate_records.append(row)
            print(
                f"    [{arm:22s} | s{seed} r{r_idx}] {cname}: val={macro_v:.2f}% "
                f"(USPTO={c_val['USPTO']['accuracy']*100:.1f}%, S2D={c_val['Symptom2Disease']['accuracy']*100:.1f}%, "
                f"Law={c_val['LawBench']['accuracy']*100:.1f}%, chars={mean_ch:.0f})",
                flush=True,
            )

    ranked_cands = sorted(candidate_records, key=lambda r: (-r["val_macro_percent"], r["mean_prompt_chars"]))
    winner = ranked_cands[0]
    summary = {
        "arm": arm,
        "seed": seed,
        "candidates": candidate_records,
        "rounds": round_meta,
        "precommitted_winner": winner,
    }
    summary_cache.parent.mkdir(parents=True, exist_ok=True)
    summary_cache.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  ==> WINNER [{arm} | seed={seed}]: {winner['system']} (val={winner['val_macro_percent']:.2f}%)",
        flush=True,
    )
    return summary


def seed_reusable_caches() -> None:
    """Import exact verified Seeds 1-3 of `scorecard_only` and `ces_agent_lens` plus shared
    baselines verbatim from `forge_clean_ab_20261216` so there is zero protocol drift."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    # Copy base_val, base_ces_val, and Banking77 split cache
    for rel in ("base_val", "base_ces_val"):
        src = CLEAN_AB_DIR / "state" / rel
        dst = STATE_DIR / rel
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)
    b77_src = CLEAN_AB_DIR / "state" / "banking77_splits.json"
    b77_dst = STATE_DIR / "banking77_splits.json"
    if b77_src.exists() and not b77_dst.exists():
        shutil.copy2(b77_src, b77_dst)

    # Copy Seeds 1-3 trajectories for scorecard_only & ces_agent_lens verbatim
    for arm in ("scorecard_only", "ces_agent_lens"):
        for s in (1, 2, 3):
            src_t = CLEAN_AB_DIR / "state" / "trajectories" / f"{arm}_seed{s}"
            dst_t = STATE_DIR / "trajectories" / f"{arm}_seed{s}"
            if src_t.exists() and not dst_t.exists():
                shutil.copytree(src_t, dst_t)

    # Copy all candidate python files and held-out test caches from forge_clean_ab_20261216
    for pyf in (CLEAN_AB_DIR / "candidates").glob("*.py"):
        dst_py = PUBLIC_CANDIDATES_DIR / pyf.name
        if not dst_py.exists():
            shutil.copy2(pyf, dst_py)

    for folder in ("mce_test", "finer_test", "b77_test"):
        src_d = CLEAN_AB_DIR / "state" / folder
        dst_d = STATE_DIR / folder
        dst_d.mkdir(parents=True, exist_ok=True)
        if src_d.exists():
            for jf in src_d.glob("*.json"):
                dst_j = dst_d / jf.name
                if not dst_j.exists():
                    shutil.copy2(jf, dst_j)


def write_preregistered_contract() -> str:
    contract = {
        "schema": "mh-phd-factorial-20261218-v1",
        "created_utc": rcms.utc_now(),
        "solver_model": rcms.SOLVER_MODEL,
        "proposer_model": rcms.PROPOSER_MODEL,
        "solver_temperature": 0.0,
        "proposer_temperature": 0.7,
        "seeds_per_arm": list(SEEDS),
        "rounds_per_seed": list(ROUNDS),
        "candidates_per_round": 3,
        "arms": list(ARMS),
        "unhinted_arms_for_paired_backfill": list(UNHINTED_ARMS),
        "backfill_rule_line": BACKFILL_RULE_LINE,
        "wrapper_max_injected_chars": 29850,
        "winner_selection_rule": "max val_macro_percent, tie-break min mean_prompt_chars (identical to forge_clean_ab_20261216)",
        "preregistered_hypotheses": [
            "H1: fewshot_all vs fewshot_5 on MCE-412, FiNER-100, Banking77-200 (stratified paired permutation + exact McNemar)",
            "H2: Round-1 Unicode/char-ngram tokenizer adoption in row-level error arms (evaltables_only, ces_agent_lens) vs scorecard_only (exact Fisher)",
            "H3: Algorithm-level pairwise accuracy across unhinted K=6 arms (exact seed-level permutation, Welch t, two-level nested bootstrap)",
            "H4: Unhinted transfer deficit (N=18 unhinted winners vs fewshot_all on FiNER-100 and Banking77-200; seed-level one-sample t & Wilcoxon)",
            "H5: Direct causal effect of BudgetBackfillWrapper (N=18 paired Wrapped - Raw on MCE-412, FiNER-100, Banking77-200; exact paired permutation + Wilcoxon)",
            "H6: Outer-loop single-rule effect (ces_lens_backfill_rule K=6 vs ces_agent_lens K=6 and vs fewshot_all; exact seed-level permutation + Welch t)",
            "H7: Mechanistic GoldIn decomposition + random-effects variance decomposition (seed vs item) + MDE power curve + Holm-Bonferroni FWER",
        ],
    }
    raw = json.dumps(contract, ensure_ascii=False, indent=2)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if not CONTRACT_PATH.exists():
        CONTRACT_PATH.write_text(raw + "\n", encoding="utf-8")
    return hashlib.sha256(CONTRACT_PATH.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def main() -> int:
    t_start = time.perf_counter()
    api_key = load_api_key_any()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    contract_sha = write_preregistered_contract()
    seed_reusable_caches()
    gateway = PacedForgeGateway(api_key, RESULTS_DIR / "attempt_ledger.jsonl", max_solver_conc=24, min_gap_s=0.40)

    train_by_ds = {ds: load_mce_dataset(ds, "train") for ds in MCE_DATASETS}
    val_by_ds = {ds: load_mce_dataset(ds, "val") for ds in MCE_DATASETS}
    test_by_ds = {ds: load_mce_dataset(ds, "test") for ds in MCE_DATASETS}
    finer_train = load_mce_dataset("FiNER", "train")
    finer_test = load_mce_dataset("FiNER", "test")
    b77_train, b77_test = rcms.load_banking77_splits()

    print(f"=== Phase 0: Loading shared validation baselines (contract={contract_sha[:12]}) ===", flush=True)
    base_classes = {"no_memory": NoMemory, "fewshot_5": rcms.FewShot5, "fewshot_all": FewShotAll}
    base_val_results: dict[str, dict[str, dict[str, Any]]] = {}
    base_ces_meta: dict[str, dict[str, Any]] = {}
    base_spans: dict[str, dict[str, Any]] = {}
    for bname, bcls in base_classes.items():
        base_val_results[bname] = {}
        for ds in MCE_DATASETS:
            base_val_results[bname][ds] = rcms.evaluate_system_split(
                system_name=bname,
                cls=bcls,
                dataset=ds,
                train_examples=train_by_ds[ds],
                eval_examples=val_by_ds[ds],
                split_name="val",
                gateway=gateway,
                cache_path=STATE_DIR / "base_val" / f"{bname}__{ds}.json",
                concurrency=6,
                keep_text=True,
            )
        base_ces_meta[bname] = rcms.log_validation_ces_evaltable(
            api_key=api_key,
            system_name=bname,
            val_eval_by_ds=base_val_results[bname],
            ces_meta_cache_path=STATE_DIR / "base_ces_val" / f"{bname}.json",
        )
        base_spans[bname] = rcms.build_raw_agent_lens_spans(bname, base_val_results[bname])

    print("\n=== Phase 1: 4-Arm K=6 Factorial Outer-Loop Search (24 trajectories, 18 new) ===", flush=True)
    jobs = [(arm, seed) for seed in SEEDS for arm in ARMS]
    traj_summaries: dict[tuple[str, int], dict[str, Any]] = {}
    # Run 6 trajectories concurrently (smoothly feeds the 40-slot paced solver semaphore)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=6)
    try:
        futs = {
            pool.submit(
                run_factorial_trajectory,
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
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            traj_summaries[k] = fut.result()
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    print("\n=== Phase 2: Held-Out Evaluations (24 Raw Winners + 18 Paired BudgetBackfillWrapper Modules) ===", flush=True)
    eval_tasks: list[tuple[str, type[MemorySystem], str, list[dict[str, Any]], list[dict[str, Any]], str, Path]] = []

    # 2a. Raw winners across all 4 arms x 6 seeds
    for arm in ARMS:
        for seed in SEEDS:
            wname = traj_summaries[(arm, seed)]["precommitted_winner"]["system"]
            py_path = PUBLIC_CANDIDATES_DIR / f"{wname}.py"
            if not py_path.exists():
                py_path = STATE_DIR / "trajectories" / f"{arm}_seed{seed}" / "candidates" / f"{wname}.py"
            wcls = rcms.load_candidate_class(wname, py_path.read_text(encoding="utf-8"))
            for ds in MCE_DATASETS:
                eval_tasks.append((wname, wcls, ds, train_by_ds[ds], test_by_ds[ds], "mce_test", STATE_DIR / "mce_test" / f"{wname}__{ds}.json"))
            eval_tasks.append((wname, wcls, "FiNER", finer_train, finer_test, "finer_test", STATE_DIR / "finer_test" / f"{wname}__FiNER.json"))
            eval_tasks.append((wname, wcls, "Banking77", b77_train, b77_test, "b77_test", STATE_DIR / "b77_test" / f"{wname}__Banking77.json"))

            # 2b. Paired BudgetBackfillWrapper for all 18 unhinted winners
            if arm in UNHINTED_ARMS:
                bf_name = f"bfwrap__{wname}"
                bf_cls = make_backfill_wrapper_class(wcls, max_injected_chars=29850)
                for ds in MCE_DATASETS:
                    eval_tasks.append((bf_name, bf_cls, ds, train_by_ds[ds], test_by_ds[ds], "mce_test_bfwrap", STATE_DIR / "mce_test_bfwrap" / f"{bf_name}__{ds}.json"))
                eval_tasks.append((bf_name, bf_cls, "FiNER", finer_train, finer_test, "finer_test_bfwrap", STATE_DIR / "finer_test_bfwrap" / f"{bf_name}__FiNER.json"))
                eval_tasks.append((bf_name, bf_cls, "Banking77", b77_train, b77_test, "b77_test_bfwrap", STATE_DIR / "b77_test_bfwrap" / f"{bf_name}__Banking77.json"))

    todo_count = sum(1 for t in eval_tasks if not t[6].exists())
    print(f"Total held-out eval files: {len(eval_tasks)} ({todo_count} to run, {len(eval_tasks) - todo_count} cached)", flush=True)

    completed_evals = 0
    epool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    try:
        efuts = {
            epool.submit(
                rcms.evaluate_system_split,
                system_name=t[0],
                cls=t[1],
                dataset=t[2],
                train_examples=t[3],
                eval_examples=t[4],
                split_name=t[5],
                gateway=gateway,
                cache_path=t[6],
                concurrency=8,
                keep_text=True,
            ): t
            for t in eval_tasks
        }
        for ef in concurrent.futures.as_completed(efuts):
            t = efuts[ef]
            res = ef.result()
            completed_evals += 1
            if completed_evals % 10 == 0 or completed_evals == len(eval_tasks):
                print(
                    f"  [Phase 2 progress {completed_evals}/{len(eval_tasks)}] "
                    f"{t[0]} | {t[2]} = {res['accuracy']*100:.1f}% (chars={res['mean_prompt_chars']:.0f})",
                    flush=True,
                )
    except Exception:
        epool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        epool.shutdown(wait=True)

    # Assemble clean summary.json
    summary_out: dict[str, Any] = {
        "schema": "mh-phd-factorial-20261218-v1",
        "completed_utc": rcms.utc_now(),
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "contract_sha256": contract_sha,
        "gateway_attempt_counts": dict(gateway._stats),
        "arms": {},
        "paired_backfill_intervention": {},
        "trajectories": {f"{arm}_seed{seed}": traj_summaries[(arm, seed)] for arm in ARMS for seed in SEEDS},
    }

    for arm in ARMS:
        arm_rows = []
        for seed in SEEDS:
            w = traj_summaries[(arm, seed)]["precommitted_winner"]
            wname = w["system"]
            mce_by = {ds: json.loads((STATE_DIR / "mce_test" / f"{wname}__{ds}.json").read_text()) for ds in MCE_DATASETS}
            fin = json.loads((STATE_DIR / "finer_test" / f"{wname}__FiNER.json").read_text())
            b77 = json.loads((STATE_DIR / "b77_test" / f"{wname}__Banking77.json").read_text())
            arm_rows.append(
                {
                    "seed": seed,
                    "winner": wname,
                    "winner_round": w["round"],
                    "val_macro_percent": w["val_macro_percent"],
                    "mce_412_macro_percent": round(statistics.mean(mce_by[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0, 2),
                    "mce_by_dataset_percent": {ds: round(mce_by[ds]["accuracy"] * 100.0, 2) for ds in MCE_DATASETS},
                    "mce_mean_prompt_chars": round(statistics.mean(mce_by[ds]["mean_prompt_chars"] for ds in MCE_DATASETS), 1),
                    "mce_cost_usd": round(sum(mce_by[ds]["total_cost_usd"] for ds in MCE_DATASETS), 4),
                    "finer_100_percent": round(fin["accuracy"] * 100.0, 2),
                    "finer_mean_prompt_chars": round(fin["mean_prompt_chars"], 1),
                    "finer_cost_usd": round(fin["total_cost_usd"], 4),
                    "banking77_200_percent": round(b77["accuracy"] * 100.0, 2),
                    "banking77_mean_prompt_chars": round(b77["mean_prompt_chars"], 1),
                    "banking77_cost_usd": round(b77["total_cost_usd"], 4),
                }
            )
        summary_out["arms"][arm] = {
            "seeds": arm_rows,
            "k6_mean_val_percent": round(statistics.mean(r["val_macro_percent"] for r in arm_rows), 2),
            "k6_sd_val_percent": round(statistics.stdev(r["val_macro_percent"] for r in arm_rows), 2),
            "k6_mean_mce_412_percent": round(statistics.mean(r["mce_412_macro_percent"] for r in arm_rows), 2),
            "k6_sd_mce_412_percent": round(statistics.stdev(r["mce_412_macro_percent"] for r in arm_rows), 2),
            "k6_mean_finer_100_percent": round(statistics.mean(r["finer_100_percent"] for r in arm_rows), 2),
            "k6_sd_finer_100_percent": round(statistics.stdev(r["finer_100_percent"] for r in arm_rows), 2),
            "k6_mean_banking77_200_percent": round(statistics.mean(r["banking77_200_percent"] for r in arm_rows), 2),
            "k6_sd_banking77_200_percent": round(statistics.stdev(r["banking77_200_percent"] for r in arm_rows), 2),
        }

    # Summarize paired backfill intervention across all 18 unhinted winners
    bf_rows = []
    for arm in UNHINTED_ARMS:
        for seed in SEEDS:
            wname = traj_summaries[(arm, seed)]["precommitted_winner"]["system"]
            bf_name = f"bfwrap__{wname}"
            raw_mce = {ds: json.loads((STATE_DIR / "mce_test" / f"{wname}__{ds}.json").read_text()) for ds in MCE_DATASETS}
            raw_fin = json.loads((STATE_DIR / "finer_test" / f"{wname}__FiNER.json").read_text())
            raw_b77 = json.loads((STATE_DIR / "b77_test" / f"{wname}__Banking77.json").read_text())
            wr_mce = {ds: json.loads((STATE_DIR / "mce_test_bfwrap" / f"{bf_name}__{ds}.json").read_text()) for ds in MCE_DATASETS}
            wr_fin = json.loads((STATE_DIR / "finer_test_bfwrap" / f"{bf_name}__FiNER.json").read_text())
            wr_b77 = json.loads((STATE_DIR / "b77_test_bfwrap" / f"{bf_name}__Banking77.json").read_text())

            r_mce_acc = statistics.mean(raw_mce[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
            w_mce_acc = statistics.mean(wr_mce[ds]["accuracy"] for ds in MCE_DATASETS) * 100.0
            bf_rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "module": wname,
                    "raw_mce": round(r_mce_acc, 2),
                    "wrapped_mce": round(w_mce_acc, 2),
                    "delta_mce": round(w_mce_acc - r_mce_acc, 2),
                    "raw_lawbench": round(raw_mce["LawBench"]["accuracy"] * 100.0, 2),
                    "wrapped_lawbench": round(wr_mce["LawBench"]["accuracy"] * 100.0, 2),
                    "raw_finer": round(raw_fin["accuracy"] * 100.0, 2),
                    "wrapped_finer": round(wr_fin["accuracy"] * 100.0, 2),
                    "delta_finer": round((wr_fin["accuracy"] - raw_fin["accuracy"]) * 100.0, 2),
                    "raw_banking77": round(raw_b77["accuracy"] * 100.0, 2),
                    "wrapped_banking77": round(wr_b77["accuracy"] * 100.0, 2),
                    "delta_banking77": round((wr_b77["accuracy"] - raw_b77["accuracy"]) * 100.0, 2),
                    "raw_b77_chars": round(raw_b77["mean_prompt_chars"], 1),
                    "wrapped_b77_chars": round(wr_b77["mean_prompt_chars"], 1),
                    "raw_finer_chars": round(raw_fin["mean_prompt_chars"], 1),
                    "wrapped_finer_chars": round(wr_fin["mean_prompt_chars"], 1),
                }
            )
    summary_out["paired_backfill_intervention"] = {
        "n_modules": len(bf_rows),
        "mean_delta_mce_pp": round(statistics.mean(r["delta_mce"] for r in bf_rows), 2),
        "mean_delta_finer_pp": round(statistics.mean(r["delta_finer"] for r in bf_rows), 2),
        "mean_delta_banking77_pp": round(statistics.mean(r["delta_banking77"] for r in bf_rows), 2),
        "rows": bf_rows,
    }

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DONE! PhD 4-Arm K=6 Factorial + 18-Module Paired Backfill COMPLETE ===", flush=True)
    for arm in ARMS:
        a = summary_out["arms"][arm]
        print(
            f"  {arm:22s}: MCE={a['k6_mean_mce_412_percent']:.2f}±{a['k6_sd_mce_412_percent']:.2f}% | "
            f"FiNER={a['k6_mean_finer_100_percent']:.2f}±{a['k6_sd_finer_100_percent']:.2f}% | "
            f"B77={a['k6_mean_banking77_200_percent']:.2f}±{a['k6_sd_banking77_200_percent']:.2f}%",
            flush=True,
        )
    pb = summary_out["paired_backfill_intervention"]
    print(
        f"  Paired Backfill (N={pb['n_modules']}): "
        f"dMCE={pb['mean_delta_mce_pp']:+.2f} pp | dFiNER={pb['mean_delta_finer_pp']:+.2f} pp | dB77={pb['mean_delta_banking77_pp']:+.2f} pp",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
