"""Label-balanced stratified memory.

Groups training examples by ground-truth label and, at predict time,
injects a balanced sample of examples per label so the model sees every
candidate answer class. Helps when label distribution is skewed.
"""

import json
import random
from collections import defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 4
MAX_LABELS = 40

PROMPT = """Solve the problem below. Examples of every possible answer class are given.

{examples}

**Problem:**
{input}

**Instructions:**
- The answer must match the format of the example answers exactly
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelBalancedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.total = 0

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.by_label[r["ground_truth"]].append({"q": q, "t": r["ground_truth"]})
            self.total += 1

    def _format(self, seed: int) -> str:
        rng = random.Random(seed)
        labels = sorted(self.by_label.keys())[:MAX_LABELS]
        parts, total = [], 0
        for lab in labels:
            exs = self.by_label[lab]
            chosen = rng.sample(exs, min(PER_LABEL, len(exs)))
            for e in chosen:
                part = f"Q: {e['q']}\nA: {e['t']}"
                if total + len(part) > MAX_CHARS - 500:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = int.from_bytes(input.encode()[:8], "big")
        examples = self._format(seed) if self.total else ""
        prompt = PROMPT.format(examples=examples, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": self.total,
        }

    def get_context_length(self) -> int:
        return len(self._format(0)) if self.total else 0

    def get_state(self) -> str:
        return json.dumps({"by_label": dict(self.by_label), "total": self.total})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.by_label = defaultdict(list, data.get("by_label", {}))
        self.total = data.get("total", 0)
