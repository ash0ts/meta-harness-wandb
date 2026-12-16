"""Character n-gram coverage memory.

Builds character n-gram (n=3..5) profiles of training inputs. At predict
time selects a diverse demonstration set maximizing query n-gram coverage
(greedy marginal-gain selection), which favors examples sharing surface
structure with the query while limiting redundancy.
"""

import hashlib
import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set[str]:
    t = " ".join(text.lower().split())
    grams = set()
    for n in (3, 4, 5):
        for i in range(len(t) - n + 1):
            grams.add(t[i:i + n])
    return grams


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class NGramCoverageMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 15) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.grams: list[set[str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.grams.append(_ngrams(ex.get("raw_question", ex["input"])))

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qg = _ngrams(query)
        remaining = set(range(len(self.examples)))
        covered: set[str] = set()
        chosen: list[int] = []
        budget = MAX_CHARS - 2500
        used = 0
        while remaining and len(chosen) < self.max_examples:
            best_i, best_gain = None, 0.0
            for i in remaining:
                gain = len(qg & self.grams[i] - covered)
                if gain > best_gain:
                    best_gain, best_i = gain, i
            if best_i is None:
                # fall back to highest raw overlap
                best_i = max(remaining, key=lambda i: len(qg & self.grams[i]))
            ex = self.examples[best_i]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if used + len(part) + 2 > budget:
                remaining.discard(best_i)
                if not chosen:
                    chosen.append(best_i)
                    return [self.examples[i] for i in chosen]
                continue
            used += len(part) + 2
            chosen.append(best_i)
            covered |= qg & self.grams[best_i]
            remaining.discard(best_i)
        return [self.examples[i] for i in chosen]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        _seed_for_input(input)
        picked = self._select(input)
        parts = [
            f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}" for ex in picked
        ]
        section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        picked = self._select("example")
        return sum(
            len(f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}") + 2
            for ex in picked
        )

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "grams": [sorted(g) for g in self.grams]}
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.grams = [set(g) for g in data.get("grams", [])]
