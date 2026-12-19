"""Prefix-routed memory: group stored examples by shared context prefix.

Clusters training examples by their leading context segment (e.g. a shared
task/context line) and, at test time, routes to the matching cluster and
uses its examples as demonstrations. Falls back to all recent examples
when no cluster matches. Domain-agnostic: only generic string structure
is used.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _prefix_key(text: str) -> str:
    """Extract a routing key from the leading context portion of an item."""
    head = text.strip().splitlines()[0] if text.strip() else ""
    # Take the first few words of the head as a coarse routing key.
    words = head.split()
    return " ".join(words[:6])


class PrefixRoutedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.groups: dict[str, list[dict[str, str]]] = {}
        self.recent: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            text = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.groups.setdefault(_prefix_key(text), []).append(ex)
            self.recent.append(ex)

    def _select(self, input: str) -> list[dict[str, str]]:
        key = _prefix_key(input)
        pool = self.groups.get(key)
        if not pool:
            # Fall back to the group with the longest shared prefix overlap.
            best, best_overlap = None, 0
            for gkey, exs in self.groups.items():
                overlap = len(set(key.split()) & set(gkey.split()))
                if overlap > best_overlap:
                    best, best_overlap = exs, overlap
            pool = best if best is not None else self.recent
        return pool[-40:]

    def _format(self, demos: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in demos:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select(input)
        prompt = PROMPT.format(
            examples_section=self._format(demos), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("")))

    def get_state(self) -> str:
        return json.dumps({"groups": self.groups, "recent": self.recent})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.groups = data.get("groups", {})
        self.recent = data.get("recent", [])
