"""Hybrid memory: per-label balanced top-k retrieval plus prototype exemplars.

Combines nearest-neighbor retrieval with per-label coverage so every known
label is represented in the demonstrations, improving label-space awareness.
"""

import json
import math
import re
from collections import defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_PER_LABEL = 2
TOP_NEIGHBORS = 8

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())


def _tf(tokens: list[str]) -> dict[str, int]:
    tf: dict[str, int] = defaultdict(int)
    for t in tokens:
        tf[t] += 1
    return dict(tf)


class HybridLabelBalancedTopKMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def _similarity(self, a: dict[str, int], b: dict[str, int]) -> float:
        if not a or not b:
            return 0.0
        num = sum(v * b.get(k, 0) for k, v in a.items())
        da = math.sqrt(sum(v * v for v in a.values()))
        db = math.sqrt(sum(v * v for v in b.values()))
        if da == 0 or db == 0:
            return 0.0
        return num / (da * db)

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q_tf = _tf(_tokens(input))
        scored = [
            (self._similarity(q_tf, ex["tf"]), -i, ex)
            for i, ex in enumerate(self.examples)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        picked: list[int] = []
        seen_ids: set[int] = set()
        per_label: dict[str, int] = defaultdict(int)
        # neighbor-first pass
        for sim, _, ex in scored[: TOP_NEIGHBORS * 4]:
            if len(picked) >= TOP_NEIGHBORS:
                break
            picked.append(ex["idx"])
            seen_ids.add(ex["idx"])
            per_label[ex["target"]] += 1
        # balance: add best example for each under-represented label
        for label in {ex["target"] for ex in self.examples}:
            while per_label.get(label, 0) < TOP_PER_LABEL:
                found = None
                for sim, _, ex in scored:
                    if ex["target"] == label and ex["idx"] not in seen_ids:
                        found = ex
                        break
                if found is None:
                    break
                seen_ids.add(found["idx"])
                picked.append(found["idx"])
                per_label[label] += 1
        return [self.examples[i] for i in picked if i < len(self.examples)]

    def _format(self, examples: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for ex in examples:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(examples), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {
                "input": r["input"],
                "target": r["ground_truth"],
                "tf": _tf(_tokens(q)),
            }
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            ex["idx"] = len(self.examples)
            self.examples.append(ex)

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        sample = self._select(self.examples[0].get("raw_question", self.examples[0]["input"]))
        return len(self._format(sample))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
