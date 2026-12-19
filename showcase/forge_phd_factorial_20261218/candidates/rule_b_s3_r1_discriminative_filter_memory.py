"""Discriminative-Filter Memory.

Learns which tokens are label-discriminative (high mutual information with
labels) during training. At predict time: (1) retrieves examples sharing
discriminative tokens with the test input, (2) if discriminative tokens
imply a dominant label, biases retrieval toward that label's examples,
(3) backfills the char budget with examples of labels not represented.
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

Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]{3,}", text.lower())]


class DiscriminativeFilterMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.token_labels: dict[str, Counter] = {}
        self.label_total: Counter = Counter()

    def _rebuild(self) -> None:
        tl: dict[str, Counter] = {}
        lt: Counter = Counter()
        for ex in self.examples:
            lt[ex["t"]] += 1
            for w in set(_tokens(ex["q"])):
                tl.setdefault(w, Counter())[ex["t"]] += 1
        self.token_labels = tl
        self.label_total = lt

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({"q": q, "t": str(r["ground_truth"])})
        self._rebuild()

    def _purity(self, w: str) -> float:
        counts = self.token_labels.get(w)
        if not counts:
            return 0.0
        n = sum(counts.values())
        if n < 2:
            return 0.0
        best = max(counts.values())
        return best / n

    def _score_example(self, ex: dict[str, Any], qset: set[str]) -> float:
        score = 0.0
        for w in set(_tokens(ex["q"])) & qset:
            score += self._purity(w)
        return score

    def _dominant_label(self, qset: set[str]) -> str | None:
        votes: Counter = Counter()
        for w in qset:
            counts = self.token_labels.get(w)
            if not counts:
                continue
            p = self._purity(w)
            if p >= 0.75:
                top, cnt = counts.most_common(1)[0]
                votes[top] += p * cnt
        if not votes:
            return None
        top, v = votes.most_common(1)[0]
        total = sum(votes.values())
        if v / total >= 0.6:
            return top
        return None

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(examples_section="(no examples yet)", input=input)
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {"n": 0}
        qset = set(_tokens(input))
        dom = self._dominant_label(qset)
        scored = sorted(self.examples, key=lambda e: -self._score_example(e, qset))
        if dom:
            scored = sorted(scored, key=lambda e: (e["t"] != dom, -self._score_example(e, qset)))
        budget = MAX_CHARS - len(input) - 400
        parts: list[str] = []
        seen_labels: set[str] = set()
        total = 0
        for ex in scored[:60]:
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            seen_labels.add(ex["t"])
        # backfill with under-represented labels
        for ex in scored:
            if ex["t"] in seen_labels:
                continue
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            seen_labels.add(ex["t"])
        section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"n": len(parts), "dom": dom}

    def get_context_length(self) -> int:
        parts = [f"Q: {e['q']}\nA: {e['t']}" for e in self.examples[:20]]
        return sum(len(p) + 2 for p in parts)

    def get_state(self) -> str:
        return json.dumps({"examples": [{"q": e["q"], "t": e["t"]} for e in self.examples]})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = [{"q": e["q"], "t": e["t"]} for e in data.get("examples", [])]
        self._rebuild()
