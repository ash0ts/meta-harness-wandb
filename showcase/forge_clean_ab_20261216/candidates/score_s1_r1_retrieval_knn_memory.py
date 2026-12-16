"""Similarity-Retrieval Memory.

Stores every training example and, at prediction time, retrieves the k most
lexically similar stored examples (token cosine similarity plus character
trigram overlap) to use as in-context demonstrations. Replaces uniform
sampling with query-conditioned selection so demonstrations always resemble
the current problem.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 28000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> Counter:
    return Counter(_WORD_RE.findall(text.lower()))


def _trigrams(text: str) -> set:
    t = text.lower()
    return {t[i:i + 3] for i in range(max(len(t) - 2, 0))}


class RetrievalKnnMemory(MemorySystem):
    """Query-conditioned retrieval of the most similar stored examples."""

    def __init__(self, llm: LLMCallable, k: int = 24) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list = []

    @staticmethod
    def _text(ex: dict) -> str:
        return ex.get("raw_question", ex["input"])

    def _index(self) -> list:
        index = []
        for ex in self.examples:
            toks = _tokens(self._text(ex))
            index.append({
                "ex": ex,
                "toks": toks,
                "norm": math.sqrt(sum(v * v for v in toks.values())),
                "tris": _trigrams(self._text(ex)),
            })
        return index

    def _score(self, q: dict, item: dict) -> float:
        dot = sum(v * item["toks"].get(t, 0) for t, v in q["toks"].items())
        cos = dot / (q["norm"] * item["norm"]) if q["norm"] and item["norm"] else 0.0
        union = q["tris"] | item["tris"]
        jac = len(q["tris"] & item["tris"]) / len(union) if union else 0.0
        return cos + jac

    def _retrieve(self, input: str) -> list:
        if not self.examples:
            return []
        q_toks = _tokens(input)
        q = {
            "toks": q_toks,
            "norm": math.sqrt(sum(v * v for v in q_toks.values())),
            "tris": _trigrams(input),
        }
        index = self._index()
        scored = sorted(
            ((self._score(q, it), i, it["ex"]) for i, it in enumerate(index)),
            key=lambda t: (-t[0], t[1]),
        )
        return [ex for _, _, ex in scored[: self.k]]

    def _format(self, examples: list) -> str:
        parts = []
        total = 0
        for ex in examples:
            part = "Q: " + self._text(ex) + "\nA: " + str(ex["target"])
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple:
        examples = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(examples), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_retrieved": len(examples),
            "num_stored": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._format(self.examples[-self.k:]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
