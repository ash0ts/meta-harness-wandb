"""TF-IDF Similarity Retrieval Memory.

Stores training examples and, at predict time, retrieves the examples most
lexically similar to the query (cosine similarity over TF-IDF token vectors)
to use as in-context demonstrations. No LLM calls during learning.
"""

import json
import math
import re
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class TfidfRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = 20) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self._df: dict[str, int] = {}
        self._dirty = True

    def _rebuild_idf(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(_tokens(ex.get("raw_question", ex["input"]))):
                df[t] = df.get(t, 0) + 1
        self._df = df
        self._dirty = False

    def _vector(self, text: str) -> dict[str, float]:
        toks = _tokens(text)
        if not toks or not self.examples:
            return {}
        n = len(self.examples)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        vec = {}
        for t, c in tf.items():
            idf = math.log((1 + n) / (1 + self._df.get(t, 0))) + 1.0
            vec[t] = (c / len(toks)) * idf
        return vec

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        small, big = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(v * big.get(k, 0.0) for k, v in small.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        if self._dirty:
            self._rebuild_idf()
        qv = self._vector(query)
        scored = []
        for ex in self.examples:
            ev = self._vector(ex.get("raw_question", ex["input"]))
            scored.append((self._cosine(qv, ev), ex))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [ex for _, ex in scored[: self.top_k]]

    def _format(self, query: str) -> str:
        parts, total = [], 0
        for ex in self._select(query):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format(input)
        prompt = (
            "Solve the problem below based on the most similar examples provided.\n\n"
            f"{examples_section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n- Follow the patterns shown in the examples above\n"
            "- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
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
        self._dirty = True

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "top_k": self.top_k})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.top_k = data.get("top_k", self.top_k)
        self._dirty = True
