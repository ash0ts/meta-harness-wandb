"""kNN Retrieval Memory.

Retrieves the training examples most similar to the test input using
character-set overlap (Jaccard on character bigrams) and uses only those
as few-shot demonstrations. More relevant, more diverse demos within the
character budget, no LLM calls during learning.
"""

import hashlib
import json
import random
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K = 24

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The examples above are the most similar known cases; follow their patterns closely
- Answer in the exact same style and format as the example answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _bigrams(s: str) -> set[str]:
    s = s.lower()
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class KnexRetrievalMemory(MemorySystem):
    """Similarity-based retrieval of demonstrations."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append(
                {
                    "q": q,
                    "target": r["ground_truth"],
                    "grams": sorted(_bigrams(q)),
                }
            )

    def _retrieve(self, input: str, k: int) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qgrams = _bigrams(input)
        scored = []
        for idx, ex in enumerate(self.examples):
            eg = set(ex["grams"])
            if eg:
                j = len(qgrams & eg) / len(qgrams | eg)
            else:
                j = 0.0
            scored.append((j, idx))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self.examples[i] for _, i in scored[:k]]

    def _format(self, input: str) -> str:
        retrieved = self._retrieve(input, K)
        rng = random.Random(_seed_for_input(input))
        retrieved = list(retrieved)
        rng.shuffle(retrieved)
        parts = []
        total = 0
        for ex in retrieved:
            part = f"Q: {ex['q']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer or "", {"full_response": response}

    def get_context_length(self) -> int:
        return min(len(self.examples), K) * 200

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
