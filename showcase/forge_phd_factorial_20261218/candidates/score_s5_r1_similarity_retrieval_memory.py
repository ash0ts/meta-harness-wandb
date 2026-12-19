"""Similarity-Retrieval Memory - retrieves nearest training examples per query.

Builds an inverted token index over training examples during learning.
At prediction time, scores stored examples by token-overlap similarity with
the query and injects the top-k most similar examples as demonstrations.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 20

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class SimilarityRetrievalMemory(MemorySystem):
    """Retrieve top-k most similar training examples as demonstrations."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, Any]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            question = r.get("raw_question", r["input"])
            self.examples.append(
                {
                    "question": question,
                    "target": r["ground_truth"],
                    "tokens": sorted(_tokens(question)),
                }
            )

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q_tokens = _tokens(input)
        if not q_tokens:
            return self.examples[-self.top_k :]
        # inverse document frequency weighting
        n = len(self.examples)
        df: Counter = Counter()
        for ex in self.examples:
            for t in set(ex["tokens"]):
                df[t] += 1
        scored = []
        for idx, ex in enumerate(self.examples):
            overlap = q_tokens.intersection(ex["tokens"])
            if not overlap:
                score = 0.0
            else:
                score = sum(math.log(1 + n / df[t]) for t in overlap) / (
                    1.0 + math.sqrt(len(ex["tokens"]))
                )
            scored.append((score, idx))
        scored.sort(key=lambda p: (-p[0], p[1]))
        return [self.examples[i] for _, i in scored[: self.top_k]]

    def _format_examples(self, input: str) -> str:
        parts = []
        total = 0
        for ex in self._retrieve(input):
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_examples(input)
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
