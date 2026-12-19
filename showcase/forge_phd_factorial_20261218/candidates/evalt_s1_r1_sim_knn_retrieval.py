"""Similarity-Retrieved Few-Shot Memory.

Stores all training examples, then at prediction time retrieves the top-k
most lexically similar examples (token-overlap scoring) as demonstrations.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 12

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _overlap_score(query_tokens: set, ex_tokens: set) -> float:
    if not ex_tokens:
        return 0.0
    common = len(query_tokens & ex_tokens)
    if common == 0:
        return 0.0
    # Normalize by query coverage plus mild IDF-like rarity weighting
    return common / (math.log(len(ex_tokens) + 2))


class SimKnnRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, Any]] = []

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = set(_tokens(input))
        scored = []
        for ex in self.examples:
            etoks = set(_tokens(ex.get("raw_question", ex["input"])))
            scored.append((_overlap_score(q, etoks), ex))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [ex for _, ex in scored[: self.top_k]]

    def _format_examples(self, input: str) -> str:
        parts = []
        total = 0
        for ex in self._retrieve(input):
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 500:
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

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
