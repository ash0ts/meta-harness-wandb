"""Character n-gram overlap retrieval memory.

Stores all training pairs and, at predict time, retrieves the k examples
most similar to the query using Jaccard similarity over character n-gram
shingle sets. Works well for inputs where local substring structure
matters more than word tokens.
"""

import hashlib
import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
K = 40

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _shingles(text: str, n: int = N) -> set[str]:
    text = re.sub(r"\s+", " ", text.strip().lower())
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class CharNgramMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, k: int = K) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            ex["shingles"] = sorted(_shingles(ex.get("raw_question", ex["input"])))
            self.examples.append(ex)

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        q = _shingles(input)
        scored = []
        for ex in self.examples:
            s = set(ex["shingles"])
            if not q or not s:
                sim = 0.0
            else:
                inter = len(q & s)
                sim = inter / (len(q) + len(s) - inter)
            scored.append((sim, ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored[: self.k]]

    def _format_examples(self, input: str) -> str:
        if not self.examples:
            return ""
        parts, total = [], 0
        for ex in self._retrieve(input):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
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

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
