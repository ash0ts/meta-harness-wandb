"""Label-balanced TF-IDF retrieval memory with label inventory prompt.

Indexes training examples with word-level TF-IDF, retrieves top neighbors
per distinct label (balanced coverage), and lists the full label inventory
so the model restricts answers to observed labels.
"""

import json
import math
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL_K = 3

PROMPT = """Solve the problem below based on the examples provided.

**Possible answers (choose from these exact forms):**
{labels}

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Your answer must exactly match one of the possible answers listed
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return [t for t in text.lower().split() if t]


class LabelBalancedRetrievalMemory(MemorySystem):
    """TF-IDF nearest neighbors per label, plus label inventory in prompt."""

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

    def _score(self, query_tf: dict[str, int], idx: int) -> float:
        tf = self._tf[idx]
        s = 0.0
        for t, c in query_tf.items():
            if t in tf:
                s += c * tf[t] * self._idf(t)
        return s

    def _format(self, input: str) -> tuple[str, str]:
        if not self.examples:
            return "", ""
        qtf: dict[str, int] = {}
        for t in _tokens(input):
            qtf[t] = qtf.get(t, 0) + 1
        by_label: dict[str, list[tuple[float, dict[str, str]]]] = {}
        for i, ex in enumerate(self.examples):
            s = self._score(qtf, i)
            by_label.setdefault(ex["target"], []).append((s, ex))
        parts = []
        total = 0
        for label in sorted(by_label, key=lambda L: -max(s for s, _ in by_label[L])):
            ranked = sorted(by_label[label], key=lambda t: t[0], reverse=True)
            for s, ex in ranked[:PER_LABEL_K]:
                if s <= 0.0:
                    break
                part = f"Q: {ex['q']}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    break
                parts.append(part)
                total += len(part) + 2
        label_block = "\n".join(f"- {L}" for L in self._labels)
        if len(label_block) > 2000:
            label_block = ""
        return "\n\n".join(parts), label_block

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples, labels = self._format(input)
        prompt = PROMPT.format(examples=examples, labels=labels or "(none)", input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response}

    def get_context_length(self) -> int:
        return min(len(self._format("")[0]), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "labels": self._labels}, indent=2
        )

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
