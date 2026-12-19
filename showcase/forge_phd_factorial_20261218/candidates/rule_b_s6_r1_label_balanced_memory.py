"""Label-balanced stratified memory.

Mechanism: deduplicate near-identical training inputs (character n-gram
Jaccard), group surviving examples by ground-truth label, and build a
demonstration set that guarantees every known label is represented,
round-robin across labels, filling the full character budget.
"""

import hashlib
import json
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
- Every possible answer category is demonstrated above; choose the closest match
- Answer in exactly the same format as the example answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _grams(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())
    if len(t) < n:
        return {t}
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class LabelBalancedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label_cap: int = 40):
        super().__init__(llm)
        self.per_label_cap = per_label_cap
        self.examples: list[dict[str, str]] = []
        self._by_label: dict[str, list[dict[str, str]]] = {}

    def _rebuild(self) -> None:
        # Deduplicate near-identical inputs within each label group.
        self._by_label = {}
        for ex in self.examples:
            label = ex["target"]
            text = ex.get("raw_question", ex["input"])
            gs = _grams(text)
            dup = False
            for other in self._by_label.get(label, []):
                og = _grams(other.get("raw_question", other["input"]))
                inter = len(gs & og)
                union = len(gs | og) or 1
                if inter / union > 0.9:
                    dup = True
                    break
            if not dup:
                self._by_label.setdefault(label, []).append(ex)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild()

    def _part(self, ex: dict[str, str]) -> str:
        return f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"

    def _select(self, input: str, seed: int) -> list[dict[str, str]]:
        if not self._by_label:
            return []
        rng = _Random(seed)
        labels = list(self._by_label.keys())
        rng.shuffle(labels)
        queues = {}
        for lab in labels:
            q = list(self._by_label[lab])
            rng.shuffle(q)
            queues[lab] = q
        chosen: list[dict[str, str]] = []
        used = 0
        per_label: dict[str, int] = {}
        progress = True
        while progress:
            progress = False
            for lab in labels:
                if per_label.get(lab, 0) >= self.per_label_cap:
                    continue
                while queues[lab]:
                    ex = queues[lab].pop(0)
                    cost = len(self._part(ex)) + 2
                    if used + cost > MAX_CHARS:
                        queues[lab] = []  # too big; skip, keep filling others
                        break
                    chosen.append(ex)
                    used += cost
                    per_label[lab] = per_label.get(lab, 0) + 1
                    progress = True
                    break
        return chosen

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        chosen = self._select(input, seed)
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(self._part(e) for e in chosen),
            input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(chosen)}

    def get_context_length(self) -> int:
        return sum(len(self._part(e)) + 2 for e in self.examples[-50:])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._rebuild()


import random as _randommod


class _Random(_randommod.Random):
    pass
