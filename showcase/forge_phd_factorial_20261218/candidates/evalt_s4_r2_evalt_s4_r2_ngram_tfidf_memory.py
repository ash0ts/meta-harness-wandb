"""Character n-gram TF-IDF similarity memory.

Indexes stored examples with character 3-grams weighted by inverse
document frequency, which works across languages and dense notations
without relying on whitespace tokenization. Retrieves the nearest
examples per query as demonstrations.
"""

import json
import math
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 30

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> dict[str, int]:
    text = text.lower()
    grams: dict[str, int] = {}
    for i in range(max(1, len(text) - N + 1)):
        g = text[i : i + N]
        grams[g] = grams.get(g, 0) + 1
    return grams


class NgramTfidfMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _idf(self) -> dict[str, float]:
        df: dict[str, int] = {}
        for ex in self.examples:
            for g in _ngrams(ex.get("raw_question", ex["input"])):
                df[g] = df.get(g, 0) + 1
        m = max(1, len(self.examples))
        return {g: math.log((m + 1) / (c + 1)) + 1.0 for g, c in df.items()}

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        idf = self._idf()
        q = _ngrams(input)
        scored = []
        for ex in self.examples:
            g = _ngrams(ex.get("raw_question", ex["input"]))
            s = sum(min(c, q.get(k, 0)) * idf.get(k, 1.0) for k, c in g.items())
            norm = math.sqrt(sum(c * c for c in g.values())) or 1.0
            scored.append((s / norm, ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored[:TOP_K]]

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
