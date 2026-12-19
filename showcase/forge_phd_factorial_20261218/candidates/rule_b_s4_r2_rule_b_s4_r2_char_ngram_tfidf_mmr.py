"""Char n-gram TF-IDF retrieval with MMR diversity and label-coverage backfill."""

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

_token_re = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")


def _terms(text: str) -> list[str]:
    out = []
    for tok in _token_re.findall(text):
        t = tok.lower()
        if len(t) > 6:
            out.append(t)
        for n in (3, 4):
            for i in range(max(1, len(t) - n + 1)):
                out.append(t[i:i + n])
    return out


def _vec(terms: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf: dict[str, int] = {}
    for t in terms:
        tf[t] = tf.get(t, 0) + 1
    v = {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in tf.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / norm for t, x in v.items()}


def _cos(a: dict[str, float], b: dict[str, float]) -> float:
    if len(b) < len(a):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


class CharNgramTfidfMmrMemory(MemorySystem):
    """Retrieve diverse relevant examples via char n-gram TF-IDF + MMR."""

    def __init__(self, llm: LLMCallable, k: int = 40, lam: float = 0.7) -> None:
        super().__init__(llm)
        self.k = k
        self.lam = lam
        self.examples: list[dict[str, str]] = []
        self._vecs: list[dict[str, float]] = []

    def _rebuild(self) -> None:
        n = len(self.examples)
        df: dict[str, int] = {}
        term_lists = []
        for ex in self.examples:
            ts = _terms(ex.get("raw_question", ex["input"]))
            term_lists.append(ts)
            for t in set(ts):
                df[t] = df.get(t, 0) + 1
        idf = {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}
        self._vecs = [_vec(ts, idf) for ts in term_lists]

    def _ranked(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        if len(self._vecs) != len(self.examples):
            self._rebuild()
        q = _vec(_terms(input), {})
        sims = [_cos(q, v) for v in self._vecs]
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[: self.k]
        # MMR selection for diversity
        selected: list[int] = []
        pool = list(order)
        while pool and len(selected) < self.k:
            best, bs = None, -1e18
            for i in pool:
                div = max((_cos(self._vecs[i], self._vecs[j]) for j in selected), default=0.0)
                s = sims[i] - self.lam * div
                if s > bs:
                    best, bs = i, s
            selected.append(best)
            pool.remove(best)
        return [self.examples[i] for i in selected]

    def _examples_section(self, input: str) -> str:
        ranked = self._ranked(input)
        parts, total, labels = [], 0, set()
        chosen = []
        for ex in ranked:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            labels.add(ex["target"])
            chosen.append(ex["input"])
        # Backfill remaining budget, prioritizing unrepresented labels
        for ex in self.examples:
            if len(parts) >= 200:
                break
            if ex["input"] in chosen:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            if ex["target"] not in labels:
                parts.append(part)
                total += len(part) + 2
                labels.add(ex["target"])
                chosen.append(ex["input"])
        for ex in self.examples:
            if total + 400 > MAX_CHARS or len(parts) >= 250:
                break
            if ex["input"] in chosen:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            chosen.append(ex["input"])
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
        self._vecs = []

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._vecs = []
