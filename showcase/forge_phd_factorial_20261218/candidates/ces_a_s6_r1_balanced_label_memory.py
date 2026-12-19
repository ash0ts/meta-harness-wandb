"""Balanced Label Memory - stratified exemplar selection with label inventory.

During learning, groups examples by ground-truth target. At predict time,
injects the full label inventory plus a balanced per-label sample of
exemplar demonstrations, jointly respecting the global character budget.
Zero LLM calls in learning.
"""

import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 2

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

**Possible answers (choose or produce one consistent with these):**
{label_list}

**Examples:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class BalancedLabelMemory(MemorySystem):
    """Store balanced per-label exemplars plus the full label inventory."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.labels: list[str] = []
        self.by_label: dict[str, list[dict[str, str]]] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            target = r["ground_truth"]
            ex = {"input": r["input"], "target": target}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            if target not in self.by_label:
                self.by_label[target] = []
                self.labels.append(target)
            self.by_label[target].append(ex)

    def _selected(self, seed: int) -> list[dict[str, str]]:
        rng = random.Random(seed)
        picked = []
        for label in self.labels:
            pool = self.by_label[label]
            picked.extend(rng.sample(pool, min(PER_LABEL, len(pool))))
        rng.shuffle(picked)
        return picked

    def _format(self, seed: int) -> tuple[str, str]:
        label_list = "\n".join(f"- {l}" for l in self.labels)
        budget = MAX_CHARS - min(len(label_list), MAX_CHARS // 2)
        parts, total = [], 0
        for ex in self._selected(seed):
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > budget:
                break
            parts.append(part)
            total += len(part) + 2
        return label_list, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = int.from_bytes(input.encode()[:8].ljust(8, b"\0"), "big")
        label_list, examples = self._format(seed)
        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list or "(none yet)",
            examples_section=examples, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response,
                        "num_labels": len(self.labels)}

    def get_context_length(self) -> int:
        label_list, examples = self._format(0)
        return len(label_list) + len(examples)

    def get_state(self) -> str:
        return json.dumps({"labels": self.labels,
                            "by_label": self.by_label}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.labels = data.get("labels", [])
        self.by_label = data.get("by_label", {})
