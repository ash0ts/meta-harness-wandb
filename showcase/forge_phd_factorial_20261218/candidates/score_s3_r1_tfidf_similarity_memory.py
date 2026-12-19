"""Similarity-based retrieval memory.

Stores all training examples and, at predict time, retrieves the k most
similar examples (bag-of-words overlap scoring) to use as demonstrations.
"""

import hashlib
import json
import math
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K = 20

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The examples above are the most similar known cases
- Follow their patterns to solve the new problem
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return sorted({w.strip(".,!?;:()'\"").lower() for w in text.split() if len(w) > 2})


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class TfidfSimilarityMemory(MemorySystem):
    """Retrieve most similar stored examples as demonstrations."""

    def __init__(self, llm: LLMCallable, k: int = K):
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        n = len(self.examples)
        if n == 0:
            self.idf = {}
            return
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in ex["tokens"]:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(n / c) for t, c in df.items()}

    def _top_similar(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = set(_tokens(input))
        scored = []
        for ex in self.examples:
            overlap = sum(self.idf.get(t, 0.0) for t in q & set(ex["tokens"]))
            norm = math.sqrt(len(ex["tokens"]) + 1)
            scored.append((overlap / norm, ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored[: self.k]]

    def _format_examples(self, examples: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for ex in examples:
            part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        rng = random.Random(_seed_for_input(input))
        top = self._top_similar(input)
        rng.shuffle(top)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(top),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({
                "raw_question": q,
                "target": r["ground_truth"],
                "tokens": _tokens(q),
            })
        self._rebuild_idf()

    def get_context_length(self) -> int:
        return len(self._format_examples(self.examples[-self.k :]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "idf": self.idf})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
