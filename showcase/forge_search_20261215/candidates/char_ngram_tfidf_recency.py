"""Char+word n-gram TF-IDF retrieval with most-similar-last ordering.

Builds a combined character (3-gram) and word unigram TF-IDF index over
training examples at learn time (pure stdlib). At predict time, retrieves the
most similar examples and orders them least-similar-first so the most similar
demonstration appears last (recency bias), improving in-context pattern match.
"""

from json import dumps, loads
from math import log, sqrt
from re import compile as _compile
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_WORD = _compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    ws = _WORD.findall(text.lower())
    t = text.lower()
    cs = ["c:" + t[i : i + 3] for i in range(len(t) - 2)]
    return ws + cs


PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class CharNgramTfidfRecency(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 40):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        df: Counter = Counter()
        for ex in self.examples:
            df.update(set(_tokens(ex.get("raw_question", ex["input"]))))
        n = max(1, len(self.examples))
        self.idf = {t: log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def _sim(self, q_toks: set[str], ex: dict[str, str]) -> float:
        text = ex.get("raw_question", ex["input"])
        tf = Counter(_tokens(text))
        if not tf:
            return 0.0
        score = 0.0
        for t in q_toks:
            if t in tf:
                score += tf[t] * self.idf.get(t, 1.0)
        norm = sqrt(sum(v * v for v in tf.values())) or 1.0
        return score / norm

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        q_toks = set(_tokens(input))
        scored = [(self._sim(q_toks, ex), i, ex) for i, ex in enumerate(self.examples)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = list(reversed(scored[: self.max_examples]))
        parts, total = [], 0
        for _, _, ex in chosen:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._examples_section(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return dumps({"examples": self.examples, "idf": self.idf})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
