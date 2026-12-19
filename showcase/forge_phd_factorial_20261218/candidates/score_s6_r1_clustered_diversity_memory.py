"""Clustered Diversity Memory - diverse demonstrations via farthest-point sampling.

Learns token vectors of training examples and, at prediction time, greedily
selects demonstrations that balance query relevance and mutual dissimilarity,
encouraging coverage of distinct patterns. Pure stdlib.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
BUDGET = 26000

PROMPT_TEMPLATE = """Solve the problem below based on the diverse examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> set[str]:
    return set(t for t in text.lower().split() if any(c.isalnum() for c in t))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


class ClusteredDiversityMemory(MemorySystem):
    """Diversity-maximal few-shot demonstration selection."""

    def __init__(self, llm: LLMCallable, k: int = 12) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qtokens = frozenset(_tokenize(input))
        tokens = [frozenset(_tokenize(ex["input"])) for ex in self.examples]
        n = len(self.examples)
        order = sorted(range(n), key=lambda i: -_jaccard(qtokens, tokens[i]))
        chosen: list[int] = [order[0]]
        while len(chosen) < min(self.k, n):
            best_i = -1
            best_score = -1.0
            for i in order:
                if i in chosen:
                    continue
                min_sim = min(_jaccard(tokens[i], tokens[c]) for c in chosen)
                score = 0.5 * _jaccard(qtokens, tokens[i]) + 0.5 * (1.0 - min_sim)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                break
            chosen.append(best_i)
        return [self.examples[i] for i in chosen]

    def _format_examples(self, input: str) -> str:
        parts: list[str] = []
        total = 0
        for ex in self._select(input):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > BUDGET:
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

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        probe = self.examples[0].get("raw_question", self.examples[0]["input"])
        return len(self._format_examples(probe))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
