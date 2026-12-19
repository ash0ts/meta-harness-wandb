"""Label-balanced memory with class prototype summaries.

Learns per-answer distributions, keeps a balanced pool of examples per answer
value (round-robin across answers so rare answers are represented), and
prepends a compact answer-frequency summary to guide the model.
"""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{summary_section}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 28000
PER_CLASS = 6


class LabelBalancedMemory(MemorySystem):
    """Balance demonstrations across observed answer values."""

    def __init__(self, llm: LLMCallable, per_class: int = PER_CLASS):
        super().__init__(llm)
        self.per_class = per_class
        self.examples: list[dict[str, str]] = []

    def _by_answer(self) -> dict[str, list[dict[str, str]]]:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for ex in self.examples:
            groups[ex["target"]].append(ex)
        return groups

    def _select(self) -> list[dict[str, str]]:
        groups = self._by_answer()
        if not groups:
            return []
        selected: list[dict[str, str]] = []
        keys = sorted(groups, key=lambda k: len(groups[k]), reverse=True)
        for k in keys:
            selected.extend(groups[k][-self.per_class :])
        return selected

    def _summary(self) -> str:
        counts = Counter(ex["target"] for ex in self.examples)
        if not counts:
            return ""
        total = sum(counts.values())
        parts = [
            f"- {ans}: {cnt} of {total} examples ({cnt * 100 // total}%)"
            for ans, cnt in counts.most_common(20)
        ]
        return "Observed answer distribution in training data:\n" + "\n".join(parts)

    def _format_examples(self, examples: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in examples:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select()
        prompt = PROMPT_TEMPLATE.format(
            summary_section=self._summary(),
            examples_section=self._format_examples(selected),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_selected": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._summary()) + len(self._format_examples(self._select()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
