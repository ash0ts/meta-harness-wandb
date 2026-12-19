"""Similarity-Retrieval Memory - retrieves the most relevant training examples
as demonstrations using token-overlap similarity (TF-IDF-like scoring with the
standard library only).

At predict time, the examples most similar to the query are shown first, so the
model sees the closest analogies rather than arbitrary examples.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The examples above are the most similar solved cases; follow their patterns closely
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


class SimilarityRetrievalMemory(MemorySystem):
    """TF-IDF-weighted token-overlap retrieval over accumulated examples."""

    def __init__(self, llm: LLMCallable, max_examples: int = 20) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self._doc_tokens: list[list[str]] = []
        self._idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self._doc_tokens))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def _score(self, q_tokens: list[str], doc_tokens: list[str]) -> float:
        q = set(q_tokens)
        d = set(doc_tokens)
        if not q or not d:
            return 0.0
        s = 0.0
        for t in q & d:
            s += self._idf.get(t, 1.0)
        return s / math.sqrt(len(q) * len(d))

    def _format_examples_section(self, input: str | None = None) -> str:
        if not self.examples:
            return ""
        if input is None:
            chosen = self.examples[-self.max_examples:]
        else:
            q_tokens = _tokens(input)
            scored = [
                (self._score(q_tokens, toks), i)
                for i, toks in enumerate(self._doc_tokens)
            ]
            scored.sort(key=lambda x: -x[0])
            chosen = [self.examples[i] for _, i in scored[: self.max_examples]]
        parts: list[str] = []
        total = 0
        for ex in chosen:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_examples_section(input)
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
            self._doc_tokens.append(_tokens(ex.get("raw_question", ex["input"])))
        self._rebuild_idf()

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "doc_tokens": self._doc_tokens}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._doc_tokens = data.get("doc_tokens", [])
        self._rebuild_idf()
