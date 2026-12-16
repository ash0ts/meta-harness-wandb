"""Hybrid Unicode-aware n-gram TF-IDF retrieval memory.

Ranks stored examples by cosine similarity over hybrid tokens (Unicode
word/symbol tokens + character bigrams), then fills the 30k context budget
with the most similar examples placed closest to the query.
"""

from json import dumps, loads
from math import log, sqrt
from re import compile as _compile
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT = """Solve the problem below using the most relevant examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- The examples are ordered by relevance; the last ones are most similar to the problem.
- Follow the exact answer format of the examples. Copy delimiters and punctuation exactly.
- Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = _compile(r"[a-z0-9]+|[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\sa-z0-9]")


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    words = _TOKEN_RE.findall(text)
    toks = list(words)
    for w in words:
        if len(w) > 1:
            for i in range(len(w) - 1):
                toks.append(w[i : i + 2])
    return toks


class HybridNgramTfidfMemory(MemorySystem):
    """Similarity-ranked few-shot retrieval with hybrid Unicode tokenization."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}

    def _build_idf(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(_tokenize(ex["input"])):
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self.idf = {t: log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def _vec(self, text: str) -> dict[str, float]:
        v: dict[str, float] = {}
        for t in _tokenize(text):
            v[t] = v.get(t, 0.0) + 1.0
        for t in v:
            v[t] *= self.idf.get(t, 1.0)
        return v

    @staticmethod
    def _cos(a: dict[str, float], b: dict[str, float]) -> float:
        if len(b) < len(a):
            a, b = b, a
        dot = sum(w * b[t] for t, w in a.items() if t in b)
        na = sqrt(sum(w * w for w in a.values()))
        nb = sqrt(sum(w * w for w in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def _ranked(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qv = self._vec(input)
        scored = [(self._cos(qv, self._vec(ex["input"])), ex) for ex in self.examples]
        scored.sort(key=lambda p: p[0])
        return [ex for _, ex in scored]

    def _examples_section(self, input: str) -> str:
        parts: list[str] = []
        total = 0
        for ex in self._ranked(input):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS - 600:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._examples_section(input)
        prompt = PROMPT.format(examples=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._build_idf()

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return dumps({"examples": self.examples, "idf": self.idf})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
