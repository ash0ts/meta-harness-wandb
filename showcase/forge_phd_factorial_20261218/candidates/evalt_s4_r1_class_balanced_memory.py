"""Class-Balanced Memory.

Keeps a per-label exemplar store and injects a balanced, round-robin set of
demonstrations covering every observed label, plus an explicit label list.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 25000
PER_CLASS = 4

PROMPT = """Solve the problem below based on the examples provided.

**Possible answers:** {labels}

{examples}

**Problem:**
{input}

Respond in JSON format with final_answer being exactly one of the possible answers.

{{"reasoning": "...", "final_answer": "..."}}"""


class ClassBalancedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.by_label: dict[str, list[dict[str, str]]] = {}

    def _format(self) -> tuple[str, str]:
        labels = sorted(self.by_label.keys())
        if not labels:
            return "", ""
        parts, total = [], 0
        for i in range(PER_CLASS):
            for lab in labels:
                bucket = self.by_label[lab]
                if i < len(bucket):
                    ex = bucket[-(i + 1)]
                    part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
                    if total + len(part) > MAX_CHARS:
                        return "\n\n".join(parts), ", ".join(labels)
                    parts.append(part)
                    total += len(part) + 2
        return "\n\n".join(parts), ", ".join(labels)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.by_label.setdefault(ex["target"], []).append(ex)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples, label_str = self._format()
        prompt = PROMPT.format(labels=label_str or "unknown", examples=examples, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_classes": len(self.by_label)}

    def get_context_length(self) -> int:
        return len(self._format()[0])

    def get_state(self) -> str:
        return json.dumps({"by_label": self.by_label})

    def set_state(self, state: str) -> None:
        self.by_label = json.loads(state).get("by_label", {})
