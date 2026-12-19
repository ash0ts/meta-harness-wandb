"""Label-prototype stratified memory.

Groups training examples by ground-truth label. At predict time, shows a
balanced, label-diverse set of demonstrations: for each label, top examples by
lexical overlap with the input (nearest to the label prototype). Backfills
remaining budget with additional per-label examples, prioritizing labels with
fewer demonstrations in the prompt.

No LLM calls in learn_from_batch; stdlib only; domain-agnostic.
"""

import json
from collections import Counter, defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _toks(text: str) -> set[str]:
    return set(text.lower().split())


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 4) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.order: list[dict[str, str]] = []

    def _part(self, ex: dict[str, str]) -> str:
        return f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"

    def _build_prompt(self, input: str) -> str:
        if not self.order:
            return PROMPT_TEMPLATE.format(examples_section="", input=input)
        q_toks = _toks(input)
        # Rank within each label by overlap with input.
        ranked: dict[str, list[dict[str, str]]] = {}
        for label, exs in self.by_label.items():
            scored = sorted(
                exs,
                key=lambda e: -len(q_toks & _toks(e.get("raw_question", e["input"]))),
            )
            ranked[label] = scored
        labels = sorted(ranked, key=lambda l: len(ranked[l]))
        parts: list[str] = []
        total = 0
        counts: Counter = Counter()
        # Round-robin across labels for balance.
        idx = 0
        selected: set[int] = set()
        while True:
            added = False
            for label in labels:
                lst = ranked[label]
                while idx < len(lst):
                    ex = lst[idx]
                    if idx in selected:
                        idx += 1
                        continue
                    part = self._part(ex)
                    if total + len(part) + 2 > MAX_CHARS:
                        idx += 1
                        continue  # skip oversized example, keep filling
                    parts.append(part)
                    total += len(part) + 2
                    counts[label] += 1
                    selected.add(idx)
                    idx += 1
                    added = True
                    break
            if not added or not labels:
                break
        # Backfill: prioritize labels with fewest demonstrations.
        for label in sorted(labels, key=lambda l: counts[l]):
            for ex in ranked[label]:
                part = self._part(ex)
                if total + len(part) + 2 > MAX_CHARS:
                    continue
                parts.append(part)
                total += len(part) + 2
                counts[label] += 1
        return PROMPT_TEMPLATE.format(examples_section="\n\n".join(parts), input=input)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._build_prompt(input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.order)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": str(r["ground_truth"])}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.by_label[ex["target"]].append(ex)
            self.order.append(ex)

    def get_context_length(self) -> int:
        if not self.order:
            return 0
        return min(MAX_CHARS, sum(len(self._part(e)) + 2 for e in self.order))

    def get_state(self) -> str:
        return json.dumps({"order": self.order}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.order = data.get("order", [])
        self.by_label = defaultdict(list)
        for ex in self.order:
            self.by_label[ex["target"]].append(ex)
