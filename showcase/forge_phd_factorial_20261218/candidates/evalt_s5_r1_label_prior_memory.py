"""Label-Prior Memory - discover the label vocabulary from training data
and show the model a compact, balanced set of exemplars per known label,
plus an explicit list of valid answers.

Targets errors where predictions use wrong label names or formats: the
prompt includes the exact set of observed answers and one demonstration
per label, so the model answers in the correct label space.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below.

**Known possible answers (choose from these exact answers):**
{label_list}

**Examples of problems and their correct answers:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Your final_answer MUST be one of the known possible answers above, using the exact same spelling and format
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelPriorMemory(MemorySystem):
    """Memory that extracts the label space and balanced exemplars per label."""

    def __init__(self, llm: LLMCallable, per_label: int = 3) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def _labels(self) -> list[str]:
        seen: dict[str, None] = {}
        for ex in self.examples:
            seen.setdefault(ex["target"], None)
        return list(seen.keys())

    def _balanced_examples(self) -> list[dict[str, str]]:
        """Pick up to per_label examples for each label, round-robin."""
        by_label: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            by_label.setdefault(ex["target"], []).append(ex)
        out: list[dict[str, str]] = []
        for label in self._labels():
            group = by_label.get(label, [])
            step = max(1, len(group) // self.per_label)
            out.extend(group[::step][: self.per_label])
        return out

    def _format_examples(self, exs: list[dict[str, str]]) -> str:
        parts = []
        total = 0
        for ex in exs:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 4000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        labels = self._labels()
        label_list = "\n".join(f"- {l}" for l in labels)
        examples_section = self._format_examples(self._balanced_examples())
        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            examples_section=examples_section,
            input=input,
        )
        if len(prompt) > MAX_CHARS:
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list, examples_section="", input=input
            )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_labels": len(labels)}

    def get_context_length(self) -> int:
        labels = self._labels()
        label_list = "\n".join(f"- {l}" for l in labels)
        return len(label_list) + len(
            self._format_examples(self._balanced_examples())
        )

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
