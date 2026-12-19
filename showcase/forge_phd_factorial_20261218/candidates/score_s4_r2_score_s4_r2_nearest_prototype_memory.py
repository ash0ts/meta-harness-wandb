"""Nearest-prototype memory: build per-class bag-of-word centroids from
training examples and retrieve demonstrations whose class prototype is
closest to the query (cosine similarity on term-frequency vectors).
"""

import json
import math
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return [t for t in text.lower().split() if t.isalnum()]


def _tf(tokens: list[str]) -> dict[str, float]:
    tf: dict[str, float] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0.0) + 1.0
    return tf


def _cos(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    if da == 0.0 or db == 0.0:
        return 0.0
    return num / (da * db)


class NearestPrototypeMemory(MemorySystem):
    """Retrieve examples whose class prototype best matches the query."""

    def __init__(self, llm: LLMCallable, per_class: int = 10) -> None:
        super().__init__(llm)
        self.per_class = per_class
        self.examples: list[dict[str, Any]] = []
        self._centroids: dict[str, dict[str, float]] = {}

    def _rebuild(self) -> None:
        groups: dict[str, list[dict[str, float]]] = {}
        for ex in self.examples:
            groups.setdefault(ex["target"], []).append(ex["tf"])
        self._centroids = {}
        for label, vecs in groups.items():
            cent: dict[str, float] = {}
            for v in vecs:
                for k, val in v.items():
                    cent[k] = cent.get(k, 0.0) + val
            n = float(len(vecs))
            self._centroids[label] = {k: v / n for k, v in cent.items()}

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tf(_tokens(input))
        ranked = sorted(
            self._centroids.items(), key=lambda kv: -_cos(q, kv[1])
        )
        chosen: list[dict[str, Any]] = []
        for label, _vec in ranked:
            pool = [e for e in self.examples if e["target"] == label]
            pool.sort(key=lambda e: -_cos(q, e["tf"]))
            chosen.extend(pool[: self.per_class])
        return chosen

    def _format(self, chosen: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for ex in chosen:
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(chosen), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(chosen)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({
                "question": q,
                "target": r["ground_truth"],
                "tf": _tf(_tokens(q)),
            })
        self._rebuild()

    def get_context_length(self) -> int:
        return len(self._format(self._select(""))) if self.examples else 0

    def get_state(self) -> str:
        slim = [
            {"question": e["question"], "target": e["target"]}
            for e in self.examples
        ]
        return json.dumps({"examples": slim})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = []
        for e in data.get("examples", []):
            self.examples.append({
                "question": e["question"],
                "target": e["target"],
                "tf": _tf(_tokens(e["question"])),
            })
        self._rebuild()
