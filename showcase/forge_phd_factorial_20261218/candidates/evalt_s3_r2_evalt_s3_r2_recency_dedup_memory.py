"""Recency-weighted stratified memory with near-duplicate removal.

Deduplicates similar training examples (to maximize unique coverage under the
character budget), then selects demonstrations balancing label coverage with
recency: round-robin across labels, newest examples first. Domain-agnostic.
"""

import json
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


def _signature(text: str) -> frozenset[str]:
    toks = re.findall(r"\w+", text.lower())
    return frozenset(t for t in toks if len(t) > 2)


class RecencyDedupMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 6) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []
        self._by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._seen_sigs: set[frozenset[str]] = set()

    def _is_dup(self, text: str) -> bool:
        sig = _signature(text)
        if not sig:
            return False
        if sig in self._seen_sigs:
            return True
        self._seen_sigs.add(sig)
        return False

    def _select(self) -> list[dict[str, str]]:
        chosen: list[dict[str, str]] = []
        for label in sorted(self._by_label.keys()):
            docs = self._by_label[label]
            chosen.extend(docs[-self.per_label :])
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
        chosen = self._select()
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
            q = ex.get("raw_question", ex["input"])
            if not self._is_dup(q):
                self._by_label[ex["target"]].append(ex)

    def get_context_length(self) -> int:
        return len(self._format(self._select()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._by_label = defaultdict(list)
        self._seen_sigs = set()
        for ex in self.examples:
            q = ex.get("raw_question", ex["input"])
            sig = _signature(q)
            if sig and sig in self._seen_sigs:
                continue
            if sig:
                self._seen_sigs.add(sig)
            self._by_label[ex["target"]].append(ex)
