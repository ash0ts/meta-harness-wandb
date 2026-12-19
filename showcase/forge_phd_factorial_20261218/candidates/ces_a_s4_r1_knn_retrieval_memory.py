"""Similarity-Retrieval Memory - retrieves the most similar training examples.

Instead of injecting all accumulated examples, it builds a token-vocabulary
index during learning and, at predict time, ranks stored examples by
word-overlap similarity with the query, injecting only the top-k nearest
demonstrations. Keeps prompts small and focused.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 12

PROMPT_TEMPLATE = """Solve the problem below based on the most similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The examples above are the most similar known cases; follow their patterns
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class KNNRetrievalMemory(MemorySystem):
    """Retrieve the k most similar stored examples as demonstrations."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tokens: list[set[str]] = []
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        if not self.examples:
            self.idf = {}
            return
        df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in toks:
                df[t] = df.get(t, 0) + 1
        n = len(self.doc_tokens)
        self.idf = {t: math.log(n / (1 + c)) for t, c in df.items()}

    def _similarities(self, input: str) -> list[float]:
        q = set(_tokens(input))
        scores = []
        for toks in self.doc_tokens:
            overlap = q & toks
            scores.append(sum(self.idf.get(t, 0.0) for t in overlap))
        return scores

    def _format_examples(self, input: str) -> str:
        if not self.examples:
            return ""
        scores = self._similarities(input)
        order = sorted(range(len(self.examples)), key=lambda i: scores[i], reverse=True)
        parts, total = [], 0
        for i in order[: self.top_k]:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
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

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.doc_tokens.append(set(_tokens(ex.get("raw_question", ex["input"]))))
        self._rebuild_idf()

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tokens = [set(_tokens(e.get("raw_question", e["input"]))) for e in self.examples]
        self._rebuild_idf()
