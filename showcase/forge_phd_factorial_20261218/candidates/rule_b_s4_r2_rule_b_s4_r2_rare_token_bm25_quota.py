"""Rare-token-boosted BM25 retrieval with per-label quotas and budget backfill."""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_tok = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")


def _tokens(text: str) -> list[str]:
    toks = _tok.findall(text.lower())
    out = []
    for t in toks:
        out.append(t)
        if len(t) > 8:
            out.extend(t[i:i + 4] for i in range(0, len(t) - 3, 2))
    return out


class RareTokenBm25QuotaMemory(MemorySystem):
    """BM25 scoring with rare-token boost; per-label quotas; budget backfill."""

    def __init__(self, llm: LLMCallable, quota: int = 6, k: int = 60) -> None:
        super().__init__(llm)
        self.quota = quota
        self.k = k
        self.examples: list[dict[str, str]] = []
        self._index: list[dict[str, int]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    def _rebuild(self) -> None:
        self._index = []
        df: dict[str, int] = {}
        lens = []
        for ex in self.examples:
            toks = _tokens(ex.get("raw_question", ex["input"]))
            lens.append(len(toks))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._index.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._idf = {t: math.log(n / (c + 0.5)) + 1.0 for t, c in df.items()}
        self._avgdl = (sum(lens) / n) or 1.0

    def _score(self, qtoks: list[str], i: int) -> float:
        tf = self._index[i]
        s = 0.0
        seen = set()
        for t in qtoks:
            if t in seen or t not in tf:
                continue
            seen.add(t)
            idf = self._idf.get(t, 1.0)
            f = tf[t]
            s += idf * f * 2.5 / (f + 1.5 * (0.3 + 0.7 * (len(tf) / self._avgdl)))
        return s

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        if len(self._index) != len(self.examples):
            self._rebuild()
        qtoks = _tokens(input)
        # rare tokens carry more weight
        qtoks_sorted = sorted(qtoks, key=lambda t: self._idf.get(t, 1.0), reverse=True)
        qtoks = qtoks_sorted[: max(60, len(qtoks) // 2)] + qtoks
        scored = sorted(
            ((self._score(qtoks, i), i) for i in range(len(self.examples))),
            key=lambda p: -p[0],
        )
        chosen: list[int] = []
        per: dict[str, int] = {}
        for s, i in scored:
            if len(chosen) >= self.k:
                break
            lab = self.examples[i]["target"]
            if per.get(lab, 0) < self.quota:
                chosen.append(i)
                per[lab] = per.get(lab, 0) + 1
        # backfill: unrepresented labels first
        for i, ex in enumerate(self.examples):
            if ex["target"] not in per:
                chosen.append(i)
                per[ex["target"]] = 1
        parts, total, setc = [], 0, set(chosen)
        for i in chosen:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        # fill remaining budget with skipped-order examples
        for i, ex in enumerate(self.examples):
            if i in setc:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._examples_section(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index = []
        self._idf = {}

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = []
        self._idf = {}
