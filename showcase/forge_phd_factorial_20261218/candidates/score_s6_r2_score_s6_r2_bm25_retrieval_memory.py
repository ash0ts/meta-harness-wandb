"""BM25-style lexical retrieval MemorySystem.

Ranks stored examples against the query using an Okapi-BM25 score over a
token vocabulary, then presents the top-k most lexically relevant examples
as in-context demonstrations. Pure standard library, no LLM calls in learn.
"""

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K1 = 1.5
B = 0.75

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25RetrievalMemory(MemorySystem):
    """Retrieve the most lexically relevant stored examples per query."""

    def __init__(self, llm: LLMCallable, top_k: int = 20) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, Any]] = []
        self._df: dict[str, int] = {}
        self._rebuild = True
        self._avgdl = 1.0

    def _index(self) -> None:
        self._df = {}
        for ex in self.examples:
            for t in set(ex["tokens"]):
                self._df[t] = self._df.get(t, 0) + 1
        lens = [len(e["tokens"]) for e in self.examples]
        self._avgdl = (sum(lens) / len(lens)) if lens else 1.0
        self._rebuild = False

    def _score(self, q_tokens: list[str], ex: dict[str, Any]) -> float:
        tf = ex["tf"]
        dl = ex["len"]
        s = 0.0
        for t in set(q_tokens):
            f = tf.get(t, 0)
            if f == 0:
                continue
            n = self._df.get(t, 0)
            idf = math.log(1 + (len(self.examples) - n + 0.5) / (n + 0.5))
            s += idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * dl / self._avgdl))
        return s

    def _select(self, query: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        if self._rebuild:
            self._index()
        q_tokens = _tokenize(query)
        scored = []
        for ex in self.examples:
            scored.append((self._score(q_tokens, ex), ex.get("order", 0), ex))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [e for _, _, e in scored[: self.top_k]]

    def _format(self, selected: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._format(self._select(input))
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for order, r in enumerate(batch_results):
            ex = {
                "input": r["input"],
                "target": r["ground_truth"],
                "order": len(self.examples) + order,
            }
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            toks = _tokenize(ex.get("raw_question", ex["input"]))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            ex["tokens"] = toks
            ex["tf"] = tf
            ex["len"] = max(len(toks), 1)
            self.examples.append(ex)
        self._rebuild = True

    def get_context_length(self) -> int:
        return len(self._format(self.examples[-self.top_k :]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "top_k": self.top_k})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.top_k = data.get("top_k", self.top_k)
        self.examples = data.get("examples", [])
        self._rebuild = True
