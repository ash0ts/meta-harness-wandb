"""Label-vocabulary constrained memory.

Learns the set of observed target labels and injects them as a closed set
of allowed answers alongside a diverse, label-balanced set of demonstrations.
This nudges the model to output answers matching observed label strings.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 3
RESERVE_LABELS = 8000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The answer MUST be one of the following known answers (copy the exact string):
{label_list}
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelVocabConstraintMemory(MemorySystem):
    """Inject observed label vocabulary plus label-balanced demos."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.labels: list[str] = []
        self.by_label: dict[str, list[dict[str, str]]] = {}

    def _examples_section(self, budget: int) -> str:
        parts: list[str] = []
        total = 0
        for label in self.labels:
            for ex in self.by_label[label][:PER_LABEL]:
                q = ex.get("raw_question", ex["input"])
                part = f"Q: {q}\nA: {ex['target']}"
                if total + len(part) > budget:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def _label_list(self, budget: int) -> str:
        lines: list[str] = []
        total = 0
        for l in self.labels:
            line = f"- {l}"
            if total + len(line) > budget:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    def _budgets(self) -> tuple[int, int]:
        ex_budget = MAX_CHARS - RESERVE_LABELS
        return ex_budget, RESERVE_LABELS

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        ex_budget, label_budget = self._budgets()
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._examples_section(ex_budget),
            input=input,
            label_list=self._label_list(label_budget),
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            t = r["ground_truth"]
            if t not in self.by_label:
                self.by_label[t] = []
                self.labels.append(t)
            self.by_label[t].append(ex)

    def get_context_length(self) -> int:
        ex_budget, label_budget = self._budgets()
        return len(self._examples_section(ex_budget)) + len(self._label_list(label_budget))

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "labels": self.labels,
             "by_label": self.by_label}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = data.get("labels", [])
        self.by_label = data.get("by_label", {})
        if not self.by_label:
            for ex in self.examples:
                t = ex["target"]
                self.by_label.setdefault(t, []).append(ex)
                if t not in self.labels:
                    self.labels.append(t)
