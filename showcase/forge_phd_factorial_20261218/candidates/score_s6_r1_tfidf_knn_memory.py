"""TF-IDF kNN Memory - retrieve most similar training examples per query.

Builds a vocabulary and inverse document frequencies over training inputs,
then at prediction time retrieves the top-k most cosine-similar examples
as in-context demonstrations. Pure stdlib.
"""

import json
import math
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return [t for t in text.lower().split() if any(c.isalnum() for c in t)]


class TfidfKnnMemory(MemorySystem):
    """Similarity-based retrieval of few-shot demonstrations."""

    def __init__(self, llm: LLMCallable, k: int = 8) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        df: Counter = Counter()
        for ex in self.examples:
            df.update(set(_tokenize(ex["input"])))
        n = max(1, len(self.examples))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _vector(self, text: str) -> dict[str, float]:
        tf = Counter(_tokenize(text))
        return {t: c * self.idf.get(t, 1.0) for t, c in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(w * b.get(t, 0.0) for t, w in a.items())
        na = math.sqrt(sum(w * w for w in a.values()))
        nb = math.sqrt(sum(w * w for w in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def _format_examples(self, input: str) -> str:
        if not self.examples:
            return ""
        qv = self._vector(input)
        scored = []
        for ex in self.examples:
            ev = self._vector(ex["input"])
            scored.append((self._cosine(qv, ev), len(ex["input"]), ex))
        scored.sort(key=lambda s: (-s[0], s[1]))
        parts, total = [], 0
        for _, _, ex in scored[: self.k]:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input), input=input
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
        self._rebuild_idf()

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_idf()
