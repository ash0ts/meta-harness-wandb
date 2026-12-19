"""Class-Prototype Memory - class-balanced demonstrations plus class priors.

Learns label statistics and, per class, a representative short example.
At prediction time, injects a small number of examples per class (balanced)
followed by a summary of class frequencies, keeping context compact.
"""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 20000
MAX_PER_CLASS = 2

PROMPT_TEMPLATE = """Solve the problem below based on the examples and label statistics provided.

{examples_section}

**Label statistics seen so far (counts):**
{label_stats}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class ClassPrototypeMemory(MemorySystem):
    """Balanced per-class exemplars plus label prior statistics."""

    def __init__(self, llm: LLMCallable, max_per_class: int = MAX_PER_CLASS) -> None:
        super().__init__(llm)
        self.max_per_class = max_per_class
        self.class_examples: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.label_counts: Counter = Counter()

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            target = str(r["ground_truth"])
            question = r.get("raw_question", r["input"])
            self.class_examples[target].append(
                {"question": question, "target": target}
            )
            self.label_counts[target] += 1

    def _format_examples(self) -> str:
        parts = []
        total = 0
        for target in sorted(self.class_examples):
            for ex in self.class_examples[target][-self.max_per_class :]:
                part = f"Q: {ex['question']}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def _format_stats(self) -> str:
        if not self.label_counts:
            return "No training data seen."
        return "\n".join(
            f"- {label}: {count}" for label, count in self.label_counts.most_common()
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(),
            label_stats=self._format_stats(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_classes": len(self.class_examples),
        }

    def get_context_length(self) -> int:
        return len(self._format_examples()) + len(self._format_stats())

    def get_state(self) -> str:
        return json.dumps(
            {
                "class_examples": self.class_examples,
                "label_counts": dict(self.label_counts),
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.class_examples = defaultdict(
            list, {k: v for k, v in data.get("class_examples", {}).items()}
        )
        self.label_counts = Counter(data.get("label_counts", {}))
