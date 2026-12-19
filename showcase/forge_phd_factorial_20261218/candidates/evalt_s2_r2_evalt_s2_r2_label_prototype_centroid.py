"""Label prototype centroid memory.

Builds a token-frequency centroid vector per observed label and retrieves,
for each query, the single nearest prototype's exemplars (plus nearest
prototypes overall) as demonstrations. Cosine similarity over term vectors.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
STOP = set("a an the of to in on for and or is are was were be been with at by from as it its this that".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOP]


class LabelPrototypeCentroidMemory(MemorySystem):
    """Nearest label-prototype retrieval of demonstrations."""

    def __init__(self, llm: LLMCallable, per_label: int = 4, top_labels: int = 3) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.top_labels = top_labels
        self.examples: list[dict[str, str]] = []
        self.labels: list[str] = []
        self.centroids: dict[str, dict[str, float]] = {}
        self.by_label: dict[str, list[dict[str, str]]] = {}

    def _centroid(self, label: str) -> dict[str, float]:
        vec: dict[str, float] = {}
        docs = 0
        for ex in self.by_label.get(label, []):
            for t in _tokens(ex.get("raw_question", ex["input"])):
                vec[t] = vec.get(t, 0.0) + 1.0
            docs += 1
        if docs:
            for t in vec:
                vec[t] /= docs
        return vec

    def _rebuild(self) -> None:
        self.centroids = {l: self._centroid(l) for l in self.labels}

    def _cosine(self, a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        small, big = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(v * big.get(k, 0.0) for k, v in small.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def _query_vec(self, input: str) -> dict[str, float]:
        vec: dict[str, float] = {}
        for t in _tokens(input):
            vec[t] = vec.get(t, 0.0) + 1.0
        return vec

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        qv = self._query_vec(input)
        ranked = sorted(self.labels, key=lambda l: -self._cosine(qv, self.centroids[l]))
        parts: list[str] = []
        total = 0
        for label in ranked[: self.top_labels]:
            for ex in self.by_label[label][: self.per_label]:
                q = ex.get("raw_question", ex["input"])
                part = f"Q: {q}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = (
            "Solve the problem below based on the examples provided.\n\n"
            + self._examples_section(input)
            + "\n\n**Problem:**\n"
            + input
            + "\n\n**Instructions:**\n- Follow the patterns shown in the examples above\n"
            + "- Respond in JSON format\n\n"
            + '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            t = r["ground_truth"]
            if t not in self.by_label:
                self.by_label[t] = []
                self.labels.append(t)
            self.by_label[t].append(ex)
        self._rebuild()

    def get_context_length(self) -> int:
        parts = 0
        for label in self.labels:
            for ex in self.by_label[label][: self.per_label * self.top_labels]:
                parts += len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 8
        return min(parts, MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "labels": self.labels,
             "by_label": self.by_label, "centroids": self.centroids}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = data.get("labels", [])
        self.by_label = data.get("by_label", {})
        self.centroids = data.get("centroids", {})
        if self.by_label and not self.centroids:
            self._rebuild()
