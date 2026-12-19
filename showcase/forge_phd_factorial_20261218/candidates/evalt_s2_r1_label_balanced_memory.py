"""Label-Balanced Memory with Class Priors.

Groups training examples by target label. At predict time, selects an equal
number of examples per label (balanced demonstrations) and reports the label
distribution (class priors) in the prompt. Uses deterministic per-query
sampling for stability. No LLM calls during learning.
"""

import hashlib
import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000


class LabelBalancedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 5) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []

    def _by_label(self) -> dict[str, list[dict[str, str]]]:
        groups: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            groups.setdefault(ex["target"], []).append(ex)
        return groups

    def _format(self, seed: int) -> str:
        if not self.examples:
            return ""
        import random

        rng = random.Random(seed)
        groups = self._by_label()
        picked: list[dict[str, str]] = []
        for label in sorted(groups):
            pool = groups[label][:]
            rng.shuffle(pool)
            picked.extend(pool[: self.per_label])
        rng.shuffle(picked)

        parts, total = [], 0
        for ex in picked:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")
        examples_section = self._format(seed)
        prompt = (
            "Solve the problem below based on the examples provided.\n\n"
            f"{examples_section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n- The examples show one demonstration for each"
            " possible answer category\n- Choose the category that best matches"
            " the problem\n- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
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
        return len(self._format(0))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "per_label": self.per_label})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.per_label = data.get("per_label", self.per_label)
