"""Label-Balanced Few-Shot Memory: equal exemplars per observed label,
with the observed label set stated in the prompt."""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

BUDGET = 24000

PROMPT = """Solve the problem below based on the examples provided.

**Possible answers observed so far:** {labels}

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The answer must be one of the possible answers listed, unless clearly impossible
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class BalancedLabelMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 3) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.by_label: dict[str, list] = defaultdict(list)
        self.label_counts: Counter = Counter()

    def _format(self) -> str:
        parts, total = [], 0
        for label in sorted(self.by_label):
            for ex in self.by_label[label][-self.per_label :]:
                q = ex.get("raw_question", ex["input"])
                part = "Q: %s\nA: %s" % (q, ex["target"])
                if total + len(part) > BUDGET:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        labels = ", ".join('"%s"' % l for l in sorted(self.label_counts)) or "(unknown)"
        prompt = PROMPT.format(labels=labels, examples=self._format(), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            b = self.by_label[ex["target"]]
            b.append(ex)
            if len(b) > 2 * self.per_label:
                del b[: len(b) - 2 * self.per_label]
            self.label_counts[ex["target"]] += 1

    def get_context_length(self) -> int:
        return len(self._format())

    def get_state(self) -> str:
        return json.dumps({"by_label": self.by_label, "label_counts": dict(self.label_counts)})

    def set_state(self, state: str) -> None:
        d = json.loads(state)
        self.by_label = defaultdict(list, {k: v for k, v in d.get("by_label", {}).items()})
        self.label_counts = Counter(d.get("label_counts", {}))
