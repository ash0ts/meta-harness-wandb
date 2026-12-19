"""Memory selecting demos that contain rare, label-discriminative tokens.

Learns which tokens are label-informative (high mutual information between
token presence and label), then prioritizes demos sharing informative tokens
with the query, breaking ties by label diversity.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_TOKEN_RE = re.compile(r"[a-z0-9']+")

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class InformativeTokenMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_demos: int = 20) -> None:
        super().__init__(llm)
        self.max_demos = max_demos
        self.examples: list[dict[str, Any]] = []
        self._token_label: dict[str, dict[str, int]] = {}
        self._label_count: dict[str, int] = {}

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(_TOKEN_RE.findall(text.lower()))

    def _rebuild_stats(self) -> None:
        self._token_label = {}
        self._label_count = {}
        for ex in self.examples:
            lab = ex["target"]
            self._label_count[lab] = self._label_count.get(lab, 0) + 1
            for t in self._tokens(ex.get("raw_question", ex["input"])):
                self._token_label.setdefault(t, {})
                self._token_label[t][lab] = self._token_label[t].get(lab, 0) + 1

    def _token_weight(self, token: str) -> float:
        dist = self._token_label.get(token)
        if not dist:
            return 0.0
        total = sum(dist.values())
        ent = -sum((c / total) * math.log(c / total) for c in dist.values())
        # low entropy over labels => discriminative token
        return max(0.0, math.log(max(1, len(self._label_count)) + 1) - ent)

    def _score(self, ex_tokens: set[str], q_tokens: set[str]) -> float:
        overlap = ex_tokens & q_tokens
        return sum(self._token_weight(t) for t in overlap)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            self.examples.append({
                "input": r["input"],
                "target": r["ground_truth"],
                "raw_question": r.get("raw_question", r["input"]),
            })
        self._rebuild_stats()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos: list[dict[str, Any]] = []
        if self.examples:
            q_tokens = self._tokens(input)
            scored = []
            for i, ex in enumerate(self.examples):
                s = self._score(self._tokens(ex.get("raw_question", ex["input"])),
                                q_tokens)
                scored.append((s, i))
            scored.sort(reverse=True)
            # round-robin across labels among top-ranked
            by_label: dict[str, list[int]] = {}
            for _, i in scored:
                by_label.setdefault(self.examples[i]["target"], []).append(i)
            order: list[list[int]] = list(by_label.values())
            picked: list[int] = []
            while len(picked) < self.max_demos and any(order):
                for lst in order:
                    if lst:
                        picked.append(lst.pop(0))
            demos = [self.examples[i] for i in picked]
        parts, total = [], 0
        for ex in demos:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(parts), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response, "num_demos": len(parts)}

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return sum(len(e.get("raw_question", e["input"])) + len(e["target"]) + 8
                   for e in self.examples[: self.max_demos])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_stats()
