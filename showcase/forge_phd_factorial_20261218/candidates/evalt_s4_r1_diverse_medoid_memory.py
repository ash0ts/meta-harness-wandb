"""Diverse Medoid Memory.

Clusters training examples by label and picks the medoid (most representative
example) of each label as a compact, diverse demonstration set.
"""

import json
import math
import re
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 25000

PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

Respond in JSON format.

{{"reasoning": "...", "final_answer": "..."}}"""


def _tok(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


class DiverseMedoidMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.medoids: list[dict[str, str]] = []

    def _select(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for ex in examples:
            groups.setdefault(ex["target"], []).append(ex)
        picked = []
        for lab in sorted(groups):
            bucket = groups[lab]
            toks = [_tok(e.get("raw_question", e["input"])) for e in bucket]
            best, best_score = 0, -1.0
            for i in range(len(bucket)):
                score = sum(_sim(toks[i], toks[j]) for j in range(len(bucket)))
                if score > best_score:
                    best, best_score = i, score
            picked.append(bucket[best])
        return picked

    def _format(self, examples: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in examples:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        batch = []
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            batch.append(ex)
        self.medoids = self._select(self.medoids + batch)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._format(self.medoids), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_medoids": len(self.medoids)}

    def get_context_length(self) -> int:
        return len(self._format(self.medoids))

    def get_state(self) -> str:
        return json.dumps({"medoids": self.medoids})

    def set_state(self, state: str) -> None:
        self.medoids = json.loads(state).get("medoids", [])
