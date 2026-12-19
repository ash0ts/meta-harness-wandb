"""Similarity-Retrieval Memory.

Stores all training examples; at predict time retrieves the k most similar
examples via character n-gram overlap (a lightweight TF-IDF-style score,
stdlib only) and injects only those as demonstrations.
"""

import json
import math
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 20

PROMPT = """Solve the problem below based on the most similar examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> dict[str, int]:
    t = text.strip().lower()
    counts: dict[str, int] = {}
    for i in range(len(t) - N + 1):
        g = t[i:i + N]
        counts[g] = counts.get(g, 0) + 1
    return counts


class RetrievalTopKMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = TOP_K):
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            key = r.get("raw_question", r["input"])
            self.examples.append({"q": key, "a": r["ground_truth"]})
        self._idf = None  # invalidate cached idf

    def _build_idf(self) -> dict[str, float]:
        if getattr(self, "_idf", None) is not None and self._idf:
            return self._idf
        df: dict[str, int] = {}
        for ex in self.examples:
            for g in _ngrams(ex["q"]):
                df[g] = df.get(g, 0) + 1
        n = max(1, len(self.examples))
        self._idf = {g: math.log(n / c) + 1.0 for g, c in df.items()}
        return self._idf

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        idf = self._build_idf()
        qg = _ngrams(query)
        qnorm = math.sqrt(sum((c * idf.get(g, 0.0)) ** 2 for g, c in qg.items())) or 1.0
        scored = []
        for ex in self.examples:
            eg = _ngrams(ex["q"])
            enorm = math.sqrt(sum((c * idf.get(g, 0.0)) ** 2 for g, c in eg.items())) or 1.0
            dot = sum(c * idf.get(g, 0.0) * qg[g]
                      for g, c in eg.items() if g in qg)
            scored.append((dot / (qnorm * enorm), ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored[: self.top_k]]

    def _format(self, examples: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in examples:
            part = f"Q: {ex['q']}\nA: {ex['a']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._retrieve(input)
        prompt = PROMPT.format(examples=self._format(examples), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_retrieved": len(examples)}

    def get_context_length(self) -> int:
        return len(self._format(self._retrieve("sample query")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._idf = None
