"""BalancedClassMemory - class-balanced demonstrations with representative exemplars.

Groups training examples by ground-truth label, selects the most
representative exemplar(s) per class (closest to the class token centroid),
and always shows every class equally so the model sees a balanced label set.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9']+", text.lower())}


class BalancedClassMemory(MemorySystem):
    """Class-balanced, centroid-representative demonstration selection."""

    def __init__(self, llm: LLMCallable, per_class: int = 3) -> None:
        super().__init__(llm)
        self.per_class = per_class
        self.class_exemplars: dict[str, list[dict[str, str]]] = {}

    def _learn(self, batch_results: list[dict[str, Any]]) -> None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in batch_results:
            label = str(r["ground_truth"])
            text = r.get("raw_question", r["input"])
            groups.setdefault(label, []).append(
                {"text": text, "tokens": _tokenize(text),
                 "target": str(r["ground_truth"])})
        for label, items in groups.items():
            # class token centroid: tokens appearing in most items
            counts: dict[str, int] = {}
            for it in items:
                for t in it["tokens"]:
                    counts[t] = counts.get(t, 0) + 1
            n = len(items)

            def representativeness(it: dict[str, Any]) -> float:
                freq = sum(counts.get(t, 0) for t in it["tokens"])
                return freq / (len(it["tokens"]) + 1e-9) / n

            items.sort(key=representativeness, reverse=True)
            chosen = items[: self.per_class]
            self.class_exemplars.setdefault(label, [])
            for it in chosen:
                self.class_exemplars[label].append(
                    {"text": it["text"], "target": it["target"]})

    def _format_examples(self) -> str:
        parts, total = [], 0
        for label in sorted(self.class_exemplars):
            for ex in self.class_exemplars[label]:
                part = f"Q: {ex['text']}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response,
                        "num_classes": len(self.class_exemplars)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        self._learn(batch_results)

    def get_context_length(self) -> int:
        return min(len(self._format_examples()), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"class_exemplars": self.class_exemplars})

    def set_state(self, state: str) -> None:
        self.class_exemplars = json.loads(state).get("class_exemplars", {})
