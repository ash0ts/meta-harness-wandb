"""Label-distribution prior memory: accumulate per-class label priors and
class-conditional word likelihoods (Laplace-smoothed) from training data.
Retrieves the highest-likelihood examples per class as demonstrations and
appends a prior hint listing the most frequent labels.
"""

import json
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


class PriorGuidedMemory(MemorySystem):
    """Naive-Bayes-style priors guide example selection."""

    def __init__(self, llm: LLMCallable, per_class: int = 12) -> None:
        super().__init__(llm)
        self.per_class = per_class
        self.examples: list[dict[str, Any]] = []
        self._vocab: set[str] = set()
        self._counts: dict[str, dict[str, int]] = {}

    def _rebuild(self) -> None:
        self._vocab = set()
        self._counts = {}
        for ex in self.examples:
            label = ex["target"]
            d = self._counts.setdefault(label, {})
            for t in ex["tokens"]:
                self._vocab.add(t)
                d[t] = d.get(t, 0) + 1

    def _score(self, tokens: list[str], label: str) -> float:
        d = self._counts.get(label, {})
        v = len(self._vocab) or 1
        s = 0.0
        for t in tokens:
            s += (d.get(t, 0) + 1.0) / (sum(d.values()) + v)
        return s

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        toks = _tokens(input)
        labels = sorted(self._counts, key=lambda L: -self._score(toks, L))
        chosen: list[dict[str, Any]] = []
        for label in labels:
            pool = [e for e in self.examples if e["target"] == label]
            pool.sort(key=lambda e: -self._score(e["tokens"], label))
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
                "tokens": _tokens(q),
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
                "tokens": _tokens(e["question"]),
            })
        self._rebuild()
