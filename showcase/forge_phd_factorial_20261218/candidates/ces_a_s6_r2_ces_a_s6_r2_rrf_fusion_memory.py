"""Reciprocal-rank fusion memory.

Runs two complementary retrievers over stored examples — a word-level
TF-IDF cosine ranker and a character n-gram overlap ranker — and fuses
their rankings with reciprocal-rank fusion (RRF). Robust across inputs
where either word tokens or character structure is the discriminative
signal.
"""

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K = 40
RRF_K = 60
NGRAM = 4

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), re.UNICODE)


def _shingles(text: str, n: int = NGRAM) -> set[str]:
    t = re.sub(r"\s+", " ", text.strip().lower())
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


class RRFFusionMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            ex["toks"] = _tokens(ex.get("raw_question", ex["input"]))
            ex["sh"] = sorted(_shingles(ex.get("raw_question", ex["input"])))
            self.examples.append(ex)

    def _word_rank(self, q_toks: list[str]) -> list[int]:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(ex["toks"]):
                df[t] = df.get(t, 0) + 1
        n = len(self.examples)
        scores = []
        qset = set(q_toks)
        for ex in self.examples:
            s = 0.0
            for t in set(ex["toks"]) & qset:
                s += math.log(1 + n / (1 + df[t]))
            scores.append(s)
        return sorted(range(n), key=lambda i: -scores[i])

    def _char_rank(self, q_sh: set[str]) -> list[int]:
        scores = []
        for ex in self.examples:
            s = set(ex["sh"])
            scores.append(len(q_sh & s) / (1 + len(s)) if q_sh and s else 0.0)
        return sorted(range(len(self.examples)), key=lambda i: -scores[i])

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        wr = self._word_rank(_tokens(input))
        cr = self._char_rank(_shingles(input))
        fuse: dict[int, float] = {}
        for rank, idx in enumerate(wr):
            fuse[idx] = fuse.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(cr):
            fuse[idx] = fuse.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        order = sorted(fuse.items(), key=lambda p: -p[1])
        return [self.examples[i] for i, _ in order[:K]]

    def _format_examples(self, input: str) -> str:
        parts, total = [], 0
        for ex in self._retrieve(input):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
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

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
