"""Character N-Gram kNN Memory.

Stores training examples and, for each query, retrieves nearest neighbors by
character n-gram cosine similarity (robust to morphology, typos, and short
texts). Neighbors vote for a label via similarity-weighted scores; the top
neighbors are also shown as demonstrations, with the majority label stated.
"""

import json
import math
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 15

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> Counter:
    t = "  " + text.lower().strip() + " "
    return Counter(t[i : i + N] for i in range(len(t) - N + 1))


def _cos(a: Counter, b: Counter) -> float:
    if len(b) < len(a):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb)


class CharNgramKnnMemory(MemorySystem):
    """kNN over character n-gram profiles with weighted label voting."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.profiles: list[Counter] = []

    def _neighbors(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        q = _ngrams(query)
        scored = [
            (_cos(q, p), e) for p, e in zip(self.profiles, self.examples)
        ]
        scored.sort(key=lambda x: -x[0])
        return scored[: self.top_k]

    def _format(self, query: str) -> str:
        neighbors = self._neighbors(query)
        if not neighbors:
            return ""
        votes: dict[str, float] = {}
        for sim, e in neighbors:
            votes[e["target"]] = votes.get(e["target"], 0.0) + sim + 1e-9
        top_label = max(votes.items(), key=lambda kv: kv[1])[0]
        parts: list[str] = []
        total = 0
        for sim, e in neighbors:
            question = e.get("raw_question", e["input"])
            part = f"Q: {question}\nA: {e['target']}"
            if total + len(part) > MAX_CHARS - 200:
                break
            parts.append(part)
            total += len(part) + 2
        header = ""
        if len(set(e["target"] for _, e in neighbors)) > 1:
            header = f"Note: the most similar examples suggest the answer: {top_label}\n\n"
        return header + "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(input), input=input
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
            self.profiles.append(_ngrams(ex["input"]))

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        probe = self.examples[0].get("raw_question", self.examples[0]["input"])
        return len(self._format(probe))

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "top_k": self.top_k}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.top_k = data.get("top_k", TOP_K)
        self.profiles = [_ngrams(e["input"]) for e in self.examples]
