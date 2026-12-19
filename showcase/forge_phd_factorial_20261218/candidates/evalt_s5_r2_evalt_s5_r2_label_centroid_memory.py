"""Label-centroid prototype memory with per-label exemplar selection.

Builds a TF-IDF centroid vector per distinct target label during training.
At prediction time, ranks labels by centroid similarity to the query, then
includes the single closest training example for each of the top labels
as demonstrations, plus a ranked label hint list.
"""

import json
import math
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_LABELS = 10

PROMPT = """Solve the problem below based on the examples provided.

**Answer styles observed (most relevant first):**
{label_hints}

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the answer formats shown in the examples above
- Prefer answers matching the listed answer styles
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return [t for t in text.lower().split() if t]


class LabelCentroidMemory(MemorySystem):
    """Per-label TF-IDF centroids guide label ranking and exemplar choice."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._tf: list[dict[str, int]] = []
        self._df: dict[str, int] = {}
        self._labels: list[str] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"], "q": q}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            tf: dict[str, int] = {}
            for t in _tokens(q):
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
            if r["ground_truth"] not in self._labels:
                self._labels.append(r["ground_truth"])

    def _idf(self, term: str) -> float:
        n = max(1, len(self.examples))
        return math.log((n + 1) / (self._df.get(term, 0) + 1)) + 1.0

    def _label_indices(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, ex in enumerate(self.examples):
            out.setdefault(ex["target"], []).append(i)
        return out

    def _centroid(self, idxs: list[int]) -> dict[str, float]:
        acc: dict[str, float] = {}
        for i in idxs:
            for t, c in self._tf[i].items():
                acc[t] = acc.get(t, 0.0) + c * self._idf(t)
        n = float(len(idxs))
        return {t: v / n for t, v in acc.items()}

    def _sim(self, qtf: dict[str, float], vec: dict[str, float]) -> float:
        s = 0.0
        for t, w in qtf.items():
            if t in vec:
                s += w * vec[t]
        return s

    def _format(self, input: str) -> tuple[str, str]:
        if not self.examples:
            return "", ""
        qtf = {t: c * self._idf(t) for t, c in
               ({tk: _tokens(input).count(tk) for tk in set(_tokens(input))}).items()}
        by_label = self._label_indices()
        ranked: list[tuple[float, str]] = []
        for label, idxs in by_label.items():
            ranked.append((self._sim(qtf, self._centroid(idxs)), label))
        ranked.sort(reverse=True)
        ranked = ranked[:TOP_LABELS]
        hints = "\n".join(f"- {label}" for _, label in ranked)
        if len(hints) > 2000:
            hints = hints[:2000]
        parts = []
        total = 0
        for _, label in ranked:
            best_i, best_s = None, -1.0
            for i in by_label[label]:
                s = self._sim(qtf, {t: c * self._idf(t) for t, c in self._tf[i].items()})
                if s > best_s:
                    best_s, best_i = s, i
            if best_i is None or best_s <= 0.0:
                continue
            ex = self.examples[best_i]
            part = f"Q: {ex['q']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts), hints

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples, hints = self._format(input)
        prompt = PROMPT.format(label_hints=hints or "(none)", examples=examples, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response}

    def get_context_length(self) -> int:
        return min(len(self._format("")[0]), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "labels": self._labels}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._labels = data.get("labels", [])
        self._tf = []
        self._df = {}
        for ex in self.examples:
            tf: dict[str, int] = {}
            for t in _tokens(ex["q"]):
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
