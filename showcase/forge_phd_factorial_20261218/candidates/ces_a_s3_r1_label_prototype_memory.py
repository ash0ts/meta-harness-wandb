"""Prototype memory: one canonical exemplar per distinct target label.

Learns the full label inventory from training data and stores one
representative (shortest) example per label. Gives the model an explicit,
complete set of valid answer formats/labels with minimal context cost.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.prototypes: dict[str, dict[str, str]] = {}
        self.label_counts: dict[str, int] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            tgt = r["ground_truth"]
            self.label_counts[tgt] = self.label_counts.get(tgt, 0) + 1
            cur = self.prototypes.get(tgt)
            if cur is None or len(q) < len(cur["q"]):
                self.prototypes[tgt] = {"q": q, "a": tgt}

    def _format(self) -> str:
        parts = []
        total = 0
        for tgt, ex in self.prototypes.items():
            part = f"Q: {ex['q']}\nA: {tgt}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = (
            "Solve the problem below. The examples show every possible kind of "
            "answer; your answer must match the format of the example answers.\n\n"
            f"{self._format()}\n\n"
            f"**Problem:**\n{input}\n\n"
            "Choose the answer whose pattern best matches this problem.\n"
            'Respond in JSON format:\n'
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.prototypes),
        }

    def get_context_length(self) -> int:
        return len(self._format())

    def get_state(self) -> str:
        return json.dumps({
            "prototypes": self.prototypes,
            "label_counts": self.label_counts,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.prototypes = data.get("prototypes", {})
        self.label_counts = data.get("label_counts", {})
