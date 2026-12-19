"""Similarity-based retrieval memory.

Learns all (input, target) pairs, then at prediction time retrieves the
k most similar examples via token-overlap scoring (TF-IDF style) and
uses only those as demonstrations, respecting the 30k char cap.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the most similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the similar examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOP_K = 20


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfRetrievalMemory(MemorySystem):
    """Retrieve the most similar training examples per query."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K):
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}

    def _build_idf(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(_tokens(ex.get("raw_question", ex["input"]))):
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self.idf = {t: math.log(n / c) + 1.0 for t, c in df.items()}

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        self._build_idf()
        q_tokens = _tokens(input)
        q_set = set(q_tokens)
        q_vec = {t: q_tokens.count(t) * self.idf.get(t, 1.0) for t in q_set}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored = []
        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            e_tokens = _tokens(text)
            e_vec = {t: e_tokens.count(t) * self.idf.get(t, 1.0) for t in set(e_tokens)}
            dot = sum(v * e_vec.get(t, 0.0) for t, v in q_vec.items())
            e_norm = math.sqrt(sum(v * v for v in e_vec.values())) or 1.0
            scored.append((dot / (q_norm * e_norm), ex))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [ex for _, ex in scored[: self.top_k]]

    def _format_examples(self, examples: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in examples:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(examples), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_retrieved": len(examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._build_idf()

    def get_context_length(self) -> int:
        return len(self._format_examples(self.examples[: self.top_k]))

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "idf": self.idf}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
