"""Label-prior demonstration memory.

Maintains per-label pools of stored demonstrations and a global label prior.
At predict time, retrieves lexically nearest examples per label (balanced,
weighted by prior frequency) so the prompt always covers every known label,
and appends a compact label-vocabulary hint. Stdlib only.
"""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
BUDGET = 24000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Known possible answers:** {label_list}

**Problem:**
{input}

**Instructions:**
- Choose the answer that best matches the patterns shown in the examples
- The final answer must exactly match one of the known possible answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LabelPriorMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 2) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.pools: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.order: list[str] = []

    def _add(self, ex: dict[str, str]) -> None:
        label = str(ex["target"])
        if label not in self.pools:
            self.order.append(label)
        self.pools[label].append(ex)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self._add(ex)

    def _sim(self, a: str, b: str) -> float:
        sa, sb = set(_tokenize(a)), set(_tokenize(b))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / (len(sa) + len(sb)) ** 0.5

    def _select(self, query: str) -> list[dict[str, str]]:
        chosen: list[dict[str, str]] = []
        for label in self.order:
            pool = self.pools[label]
            ranked = sorted(pool, key=lambda ex: -self._sim(query, ex.get("raw_question", ex["input"])))
            take = self.per_label if len(self.order) <= 40 else 1
            chosen.extend(ranked[:take])
        return chosen

    def _format(self, demos: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in demos:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > BUDGET:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select(input)
        labels = "; ".join(self.order)
        if len(labels) > 3000:
            labels = labels[:3000]
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(demos), label_list=labels, input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_labels": len(self.order)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("sample query")))

    def get_state(self) -> str:
        return json.dumps({"pools": dict(self.pools), "order": self.order})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.pools = defaultdict(list)
        self.order = []
        for label in data.get("order", []):
            for ex in data.get("pools", {}).get(label, []):
                self._add(ex)
