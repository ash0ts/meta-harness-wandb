"""BM25 Retrieval Memory.

Stores training examples and retrieves the most relevant ones for each query
using a standard BM25 lexical scoring function over tokenized text. Retrieved
examples are injected as few-shot demonstrations.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K1 = 1.5
B = 0.75
TOP_K = 20

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25RetrievalMemory(MemorySystem):
    """Retrieve the most lexically relevant training examples via BM25."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_len: list[int] = []
        self.avg_len: float = 1.0
        self.df: dict[str, int] = {}
        self.N: int = 0

    def _index(self) -> None:
        self.doc_tokens = [_tokens(e["input"]) for e in self.examples]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.N = len(self.doc_tokens)
        self.avg_len = (sum(self.doc_len) / self.N) if self.N else 1.0
        self.df = {}
        for toks in self.doc_tokens:
            for term in set(toks):
                self.df[term] = self.df.get(term, 0) + 1

    def _score(self, q_terms: list[str], i: int) -> float:
        toks = self.doc_tokens[i]
        if not toks:
            return 0.0
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            n = self.df.get(term, 0)
            idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
            norm = f * (K1 + 1) / (f + K1 * (1 - B + B * self.doc_len[i] / self.avg_len))
            score += idf * norm
        return score

    def _format_examples(self, query: str) -> str:
        if not self.examples:
            return ""
        q_terms = _tokens(query)
        ranked = sorted(range(self.N), key=lambda i: -self._score(q_terms, i))
        parts: list[str] = []
        total = 0
        for i in ranked[: self.top_k]:
            e = self.examples[i]
            question = e.get("raw_question", e["input"])
            part = f"Q: {question}\nA: {e['target']}"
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

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        probe = self.examples[0].get("raw_question", self.examples[0]["input"])
        return len(self._format_examples(probe))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "top_k": self.top_k}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.top_k = data.get("top_k", TOP_K)
        self._index()
