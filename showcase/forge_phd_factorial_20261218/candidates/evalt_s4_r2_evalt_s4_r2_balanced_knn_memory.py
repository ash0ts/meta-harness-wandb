"""Similarity memory with per-class quotas.

Retrieves the nearest stored examples to the query using token-overlap
similarity, but enforces a per-class quota so each known class keeps at
least a minimum number of demonstrations. Combines nearest-neighbour
precision with class-coverage.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_CLASS_QUOTA = 2
TOTAL_LIMIT = 40

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(text.lower().split())


class BalancedKnnMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    @staticmethod
    def _sim(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        scored = []
        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            scored.append((self._sim(q, _tokens(text)), ex))
        scored.sort(key=lambda p: -p[0])

        selected: list[dict[str, str]] = []
        counts: dict[str, int] = {}
        # First pass: fill per-class quota with the most similar per class.
        for _, ex in scored:
            t = ex["target"]
            if counts.get(t, 0) < PER_CLASS_QUOTA:
                selected.append(ex)
                counts[t] = counts.get(t, 0) + 1
            if len(selected) >= TOTAL_LIMIT:
                break
        # Second pass: top up with the globally most similar leftovers.
        rest = [ex for _, ex in scored if ex not in selected]
        for ex in rest:
            if len(selected) >= TOTAL_LIMIT:
                break
            selected.append(ex)
        return selected

    def _format(self, selected: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format(self._select(input))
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
        return len(self._format(self._select("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
