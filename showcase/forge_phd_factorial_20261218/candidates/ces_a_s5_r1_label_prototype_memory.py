"""Label-Prototype Memory.

Learns the label space from training data and, at predict time, retrieves the
most similar examples per candidate label to build a compact, label-structured
demonstration set. Also injects the full list of seen labels so the model is
constrained to valid outputs (addressing label-mismatch errors).
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 3
N = 4

PROMPT = """You are a classification expert. Answer using ONLY labels from the known label list below.

**Known labels:**
{labels}

**Examples (grouped by label):**
{examples}

**Problem:**
{input}

**Instructions:**
- Match the pattern of the examples
- Your answer must use one of the known labels, formatted exactly like the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set[str]:
    t = text.strip().lower()
    return {t[i:i + N] for i in range(len(t) - N + 1)}


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = PER_LABEL):
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []
        self.labels: list[str] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            a = r["ground_truth"]
            self.examples.append({"q": q, "a": a})
            if a not in self.labels:
                self.labels.append(a)

    def _similarity(self, q1: str, q2: str) -> float:
        s1, s2 = _ngrams(q1), _ngrams(q2)
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    def _select(self, query: str) -> list[dict[str, str]]:
        chosen: list[dict[str, str]] = []
        for label in self.labels:
            pool = [e for e in self.examples if e["a"] == label]
            if not pool:
                continue
            pool.sort(key=lambda e: -self._similarity(query, e["q"]))
            chosen.extend(pool[: self.per_label])
        return chosen

    def _format(self, chosen: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in chosen:
            part = f"Q: {ex['q']}\nA: {ex['a']}"
            if total + len(part) > MAX_CHARS // 2:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        labels = "; ".join(self.labels)
        prompt = PROMPT.format(labels=labels, examples=self._format(chosen), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_labels": len(self.labels)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("sample query")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "labels": self.labels})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = data.get("labels", [])
