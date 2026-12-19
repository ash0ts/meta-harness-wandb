"""BM25 lexical retrieval memory with label-balanced budget backfill.

Ranks training examples against the query with BM25 (length-normalized,
IDF-weighted term matching), then fills the remaining character budget with
additional examples prioritizing labels not yet represented in the prompt.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+|[^\w\s]")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25LabelBalancedMemory(MemorySystem):
    """BM25 retrieval with label-coverage backfill under a char budget."""

    def __init__(self, llm: LLMCallable, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(llm)
        self.k1 = k1
        self.b = b
        self.examples: list[dict[str, str]] = []
        self._doc_tokens: list[Counter] = []
        self._doc_len: list[int] = []
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._labels: list[str] = []

    def _index(self) -> None:
        self._doc_tokens = [Counter(_tokens(e.get("raw_question", e["input"]))) for e in self.examples]
        self._doc_len = [sum(c.values()) for c in self._doc_tokens]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 1.0
        df: Counter = Counter()
        for c in self._doc_tokens:
            df.update(c.keys())
        n = max(len(self._doc_tokens), 1)
        self._idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._labels = [e["target"] for e in self.examples]

    def _score(self, q_tokens: Counter) -> list[float]:
        scores = []
        for c, dl in zip(self._doc_tokens, self._doc_len):
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-9))
            for t, tf in q_tokens.items():
                f = c.get(t, 0)
                if f:
                    s += self._idf.get(t, 0.0) * f * (self.k1 + 1.0) / (f + norm)
            scores.append(s)
        return scores

    def _format(self, chosen: list[int]) -> str:
        parts, total = [], 0
        for i in chosen:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if self.examples:
            if not self._doc_tokens:
                self._index()
            q = Counter(_tokens(input))
            scores = self._score(q)
            order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
            top = order[:25]
            seen = {self._labels[i] for i in top}
            chosen = list(top)
            # Backfill remaining budget prioritizing unseen labels.
            rest = [i for i in order[25:]]
            rest.sort(key=lambda i: (self._labels[i] in seen, -scores[i]))
            for i in rest:
                if self._labels[i] not in seen:
                    seen.add(self._labels[i])
                chosen.append(i)
            examples_section = self._format(chosen)
        else:
            examples_section = ""
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index()

    def get_context_length(self) -> int:
        return len(self._format(list(range(len(self.examples)))))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._doc_tokens = []
        self._index()
