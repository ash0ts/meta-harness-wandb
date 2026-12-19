"""Character n-gram cosine similarity retrieval memory.

Stores training examples, retrieves top-k neighbors by character n-gram
cosine similarity, and formats them as demonstrations. N-gram overlap works
across languages and structured string formats alike.
"""

import json
import math
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 20

PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> dict[str, int]:
    text = text.strip()
    if len(text) < N:
        return {text: 1} if text else {}
    counts: dict[str, int] = {}
    for i in range(len(text) - N + 1):
        g = text[i : i + N]
        counts[g] = counts.get(g, 0) + 1
    return counts


def _cosine(a: dict[str, int], b: dict[str, int]) -> float:
    if len(a) < len(b):
        a, b = b, a
    dot = 0
    for g, c in a.items():
        if g in b:
            dot += c * b[g]
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(c * c for c in a.values()))
    nb = math.sqrt(sum(c * c for c in b.values()))
    return dot / (na * nb)


class NgramVoteMemory(MemorySystem):
    """Retrieve nearest examples via character n-gram cosine similarity."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._vecs: list[dict[str, int]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"], "q": q}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._vecs.append(_ngrams(q))

    def _retrieve(self, input: str, k: int) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qv = _ngrams(input)
        scored = [
            (_cosine(qv, v), i) for i, v in enumerate(self._vecs)
        ]
        scored.sort(key=lambda t: t[0], reverse=True)
        picked: list[dict[str, str]] = []
        for score, idx in scored[:k]:
            if score <= 0.0:
                break
            picked.append(self.examples[idx])
        return picked

    def _format(self, input: str) -> str:
        picked = self._retrieve(input, TOP_K)
        parts = []
        total = 0
        for ex in picked:
            part = f"Q: {ex['q']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response}

    def get_context_length(self) -> int:
        return min(len(self._format("")), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._vecs = [_ngrams(e["q"]) for e in self.examples]
