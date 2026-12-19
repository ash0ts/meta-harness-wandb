"""Label-prototype memory.

Clusters stored examples by their target label and builds a centroid bag-of-words
prototype per label. At predict time, scores each label prototype against the
query and retrieves the nearest exemplars per competing label, so the context
always shows contrasting candidates.
"""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 3
MAX_LABELS = 15

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Compare the problem carefully against each candidate category shown above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), re.UNICODE)


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.proto: dict[str, dict[str, float]] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.by_label[ex["target"]].append(ex)
        self._build_prototypes()

    def _build_prototypes(self) -> None:
        self.proto = {}
        for label, exs in self.by_label.items():
            cnt: Counter = Counter()
            for ex in exs:
                cnt.update(_tokens(ex.get("raw_question", ex["input"])))
            self.proto[label] = {t: c / len(exs) for t, c in cnt.items()}

    def _rank_labels(self, input: str) -> list[str]:
        q = set(_tokens(input))
        scores = []
        for label, tf in self.proto.items():
            s = sum(v for t, v in tf.items() if t in q)
            scores.append((s, label))
        scores.sort(key=lambda p: -p[0])
        return [lbl for _, lbl in scores[:MAX_LABELS]]

    def _format_examples(self, input: str) -> str:
        if not self.by_label:
            return ""
        parts, total = [], 0
        for label in self._rank_labels(input):
            exs = self.by_label[label][:PER_LABEL]
            for ex in exs:
                q = ex.get("raw_question", ex["input"])
                part = f"Q: {q}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.by_label),
        }

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"by_label": self.by_label})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.by_label = defaultdict(list, {k: v for k, v in data.get("by_label", {}).items()})
        self._build_prototypes()
