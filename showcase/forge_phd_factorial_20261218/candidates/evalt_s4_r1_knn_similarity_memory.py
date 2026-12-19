"""kNN Similarity Memory.

Stores all training examples; at predict time retrieves the k most similar
examples by token-overlap similarity and uses them as demonstrations.
"""

import json
import math
import re
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K = 12

PROMPT = """Solve the problem below based on the similar examples provided.

{examples}

**Problem:**
{input}

Respond in JSON format.

{{"reasoning": "...", "final_answer": "..."}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KNNSimilarityMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    @staticmethod
    def _sim(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / math.sqrt(len(a) * len(b))

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        q = set(_tokens(input))
        scored = [
            (self._sim(q, set(_tokens(ex.get("raw_question", ex["input"])))), -i, ex)
            for i, ex in enumerate(self.examples)
        ]
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [ex for s, _, ex in scored[:K] if s > 0]

    def _format(self, examples: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in examples:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._retrieve(input)
        prompt = PROMPT.format(examples=self._format(examples), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_retrieved": len(examples)}

    def get_context_length(self) -> int:
        return len(self._format(self._retrieve("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
