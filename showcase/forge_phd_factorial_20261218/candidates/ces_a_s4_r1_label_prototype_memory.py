"""Label-Prototype Memory - keeps one representative example per distinct label.

During learning, it tracks every distinct target label it has seen and stores
a compact prototype example for each. At predict time it injects the label list
plus one demonstration per label, giving the solver full label-space coverage
with a small prompt.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below.

The known possible answers are listed with one example each:

{examples_section}

**Problem:**
{input}

**Instructions:**
- Choose the answer that best matches the problem, following the patterns shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class LabelPrototypeMemory(MemorySystem):
    """Store one prototype example per distinct label; expose the label space."""

    def __init__(self, llm: LLMCallable, max_per_label: int = 1) -> None:
        super().__init__(llm)
        self.max_per_label = max_per_label
        self.prototypes: dict[str, list[dict[str, str]]] = {}

    def _format_examples(self) -> str:
        parts, total = [], 0
        for label, protos in self.prototypes.items():
            for ex in protos[: self.max_per_label]:
                q = ex.get("raw_question", ex["input"])
                part = f"Q: {q}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_examples()
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.prototypes),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = str(r["ground_truth"])
            ex = {"input": r["input"], "target": label}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            bucket = self.prototypes.setdefault(label, [])
            bucket.append(ex)
            # Keep the shortest prototype (most concise) per label.
            if len(bucket) > 4:
                bucket.sort(key=lambda e: len(e.get("raw_question", e["input"])))
                del bucket[3:]

    def get_context_length(self) -> int:
        return len(self._format_examples())

    def get_state(self) -> str:
        return json.dumps({"prototypes": self.prototypes}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.prototypes = data.get("prototypes", {})
