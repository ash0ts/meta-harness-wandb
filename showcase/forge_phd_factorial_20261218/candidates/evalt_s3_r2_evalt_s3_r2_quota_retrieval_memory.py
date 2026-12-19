"""TF-IDF retrieval with per-label quotas.

Retrieves examples most similar to the query (token overlap), but enforces a
per-label quota so demonstrations cover many labels. Domain-agnostic.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class QuotaRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label_quota: int = 3, max_examples: int = 40) -> None:
        super().__init__(llm)
        self.per_label_quota = per_label_quota
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._df: Counter = Counter()
        self._n_docs = 0

    def _rebuild_idf(self) -> None:
        self._df = Counter()
        for ex in self.examples:
            for t in _tokens(ex.get("raw_question", ex["input"])):
                self._df[t] += 1
        self._n_docs = max(1, len(self.examples))
        self._idf = {t: math.log(self._n_docs / (1.0 + c)) for t, c in self._df.items()}

    def _score(self, query_tokens: set[str], ex: dict[str, str]) -> float:
        ex_tokens = _tokens(ex.get("raw_question", ex["input"]))
        return sum(self._idf.get(t, 0.0) for t in query_tokens & ex_tokens)

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        ranked = sorted(
            self.examples,
            key=lambda ex: self._score(q, ex),
            reverse=True,
        )
        per_label: Counter = Counter()
        chosen: list[dict[str, str]] = []
        for ex in ranked:
            lab = ex["target"]
            if per_label[lab] < self.per_label_quota:
                chosen.append(ex)
                per_label[lab] += 1
            if len(chosen) >= self.max_examples:
                break
        # Fill remaining slots with top-ranked regardless of quota
        if len(chosen) < self.max_examples:
            seen = {id(e) for e in chosen}
            for ex in ranked:
                if id(ex) in seen:
                    continue
                chosen.append(ex)
                if len(chosen) >= self.max_examples:
                    break
        return chosen

    def _format(self, chosen: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in chosen:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        prompt = PROMPT.format(examples_section=self._format(chosen), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(chosen),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_idf()

    def get_context_length(self) -> int:
        return len(self._format(self._select("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_idf()
