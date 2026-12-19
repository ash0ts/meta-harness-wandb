"""Prototype memory with explicit label inventory.

Maintains a centroid token profile per known class and retrieves the
most similar examples per class, plus a small global nearest set. The
prompt also lists every known label so the model constrains its answer
to the observed label set.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 28000
PER_CLASS = 2
GLOBAL_K = 10

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Known possible answers:**
{label_list}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The answer must be one of the known possible answers, formatted exactly as shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(text.lower().split())


class PrototypeLabelMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    @staticmethod
    def _sim(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        by_class: dict[str, list[tuple[float, dict[str, str]]]] = {}
        all_scored: list[tuple[float, dict[str, str]]] = []
        for ex in self.examples:
            s = self._sim(q, _tokens(ex.get("raw_question", ex["input"])))
            by_class.setdefault(ex["target"], []).append((s, ex))
            all_scored.append((s, ex))
        selected: list[dict[str, str]] = []
        for label in sorted(by_class):
            bucket = sorted(by_class[label], key=lambda p: -p[0])
            selected.extend(ex for _, ex in bucket[:PER_CLASS])
        all_scored.sort(key=lambda p: -p[0])
        for _, ex in all_scored:
            if len(selected) >= PER_CLASS * len(by_class) + GLOBAL_K:
                break
            if ex not in selected:
                selected.append(ex)
        return selected

    def _label_list(self) -> str:
        return "; ".join(sorted({ex["target"] for ex in self.examples}))

    def _format(self, selected: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(selected),
            label_list=self._label_list(),
            input=input,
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

    def get_context_length(self) -> int:
        return len(self._format(self._select(""))) + len(self._label_list())

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
