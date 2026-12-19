"""SimilarityRetrievalMemory - retrieve most similar examples by token overlap.

Builds a token index over training examples; at predict time selects the
demonstrations most similar to the query (Jaccard-style overlap on content
words), so only relevant examples consume the context budget.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
STOPWORDS = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or",
             "for", "on", "at", "by", "with", "as", "that", "this", "it"}

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9']+", text.lower())
            if t not in STOPWORDS and len(t) > 1}


class SimilarityRetrievalMemory(MemorySystem):
    """Retrieve nearest examples by lexical overlap for demonstrations."""

    def __init__(self, llm: LLMCallable, k: int = 20) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, Any]] = []

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q_tokens = _tokenize(input)
        scored = []
        for ex in self.examples:
            ex_tokens = set(ex["tokens"])
            overlap = len(q_tokens & ex_tokens)
            score = overlap / (len(q_tokens) + len(ex_tokens) - overlap + 1e-9)
            scored.append((score, overlap, ex))
        scored.sort(key=lambda s: (-s[0], -s[1]))
        return [ex for _, _, ex in scored[: self.k]]

    def _format_examples(self, input: str) -> str:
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
            examples_section=self._format_examples(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response,
                        "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            text = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"],
                  "tokens": sorted(_tokenize(text))}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        sample = " ".join(e.get("raw_question", e["input"])
                          for e in self.examples[: self.k])
        return min(len(self._format_examples(sample)), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
