"""BM25-style lexical retrieval memory.

Scores stored examples against the query with a BM25-like term weighting
(Okapi BM25 with k1/b parameters) and injects the top-ranked examples as
few-shot demonstrations. Pure standard library.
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

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25LexicalMemory(MemorySystem):
    """Rank stored examples by BM25 similarity to the query."""

    def __init__(self, llm: LLMCallable, max_examples: int = 20) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_len: list[int] = []
        self.df: dict[str, int] = {}
        self.avg_len = 0.0

    def _index(self, text: str) -> list[str]:
        return _tokens(text)

    def _rebuild_stats(self) -> None:
        self.df = {}
        for toks in self.doc_tokens:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 1.0

    def _score(self, q_tokens: list[str], idx: int) -> float:
        toks = self.doc_tokens[idx]
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        n = len(self.doc_tokens)
        dl = self.doc_len[idx] or 1
        score = 0.0
        for qt in q_tokens:
            f = tf.get(qt)
            if not f:
                continue
            df = self.df.get(qt, 0)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            score += idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * dl / self.avg_len))
        return score

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q_tokens = self._index(input)
        scored = sorted(
            range(len(self.examples)),
            key=lambda i: -self._score(q_tokens, i),
        )
        chosen: list[dict[str, str]] = []
        total = 0
        for i in scored[: self.max_examples]:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            chosen.append(ex)
            total += len(part) + 2
        return chosen

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        parts = [
            f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}" for e in chosen
        ]
        section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.doc_tokens.append(self._index(ex.get("raw_question", ex["input"])))
        self._rebuild_stats()

    def get_context_length(self) -> int:
        return sum(
            len(e.get("raw_question", e["input"])) + len(e["target"]) + 8
            for e in self.examples[-self.max_examples :]
        )

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "doc_tokens": self.doc_tokens}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tokens = data.get("doc_tokens", [])
        self._rebuild_stats()
