"""Diversity memory: cluster training examples by character-shingle overlap.

Builds a compact, diverse demonstration set via greedy max-coverage over
4-gram shingle sets: each selected example adds maximal uncovered content.
Aims for broad coverage of the training distribution within the char budget.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_SRE = re.compile(r"[\w]+", re.UNICODE)


def _shingles(text: str, k: int = 4) -> set:
    words = _SRE.findall(text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


class DiversityClusterMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 40) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self._sh: list[set] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({"q": q, "a": r["ground_truth"]})
            self._sh.append(_shingles(q))

    def _select(self) -> list[int]:
        n = len(self.examples)
        if n <= self.max_examples:
            return list(range(n))
        covered: set = set()
        chosen: list[int] = []
        avail = set(range(n))
        while avail and len(chosen) < self.max_examples:
            best_i, best_gain = None, 0
            for i in sorted(avail):
                gain = len(self._sh[i] - covered)
                if gain > best_gain:
                    best_i, best_gain = i, gain
            if best_i is None or best_gain == 0:
                break
            chosen.append(best_i)
            covered |= self._sh[best_i]
            avail.discard(best_i)
        if len(chosen) < self.max_examples:
            chosen.extend(sorted(avail)[: self.max_examples - len(chosen)])
        return chosen

    def _format(self, idxs: list[int]) -> str:
        parts = []
        total = 0
        for i in idxs:
            ex = self.examples[i]
            part = f"Q: {ex['q']}\nA: {ex['a']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        idxs = self._select()
        prompt = (
            "Solve the problem below based on the diverse examples provided.\n\n"
            f"{self._format(idxs)}\n\n"
            f"**Problem:**\n{input}\n\n"
            "Follow the patterns shown in the examples above.\n"
            'Respond in JSON format:\n'
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_used": len(idxs)}

    def get_context_length(self) -> int:
        return len(self._format(self._select()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._sh = [_shingles(e["q"]) for e in self.examples]
