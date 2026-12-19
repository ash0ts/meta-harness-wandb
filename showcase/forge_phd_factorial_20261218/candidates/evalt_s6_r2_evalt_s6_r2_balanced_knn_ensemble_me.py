"""Balanced kNN ensemble memory: label-balanced retrieval with medoid fill.

Combines two round-1 winners: retrieves nearest examples by token overlap
while guaranteeing coverage of every distinct answer (balanced prototypes),
then fills remaining demo slots with the globally nearest neighbors. Keeps
demos within the character budget.
"""

import json
import re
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
- Consider every distinct answer type demonstrated
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD = re.compile(r"\w+")


def _tokens(text: str) -> set:
    return set(_WORD.findall(text.lower()))


class BalancedKnnEnsembleMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_demos: int = 14) -> None:
        super().__init__(llm)
        self.max_demos = max_demos
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def _scored(self, input: str):
        q = _tokens(input)
        out = []
        for ex in self.examples:
            t = _tokens(ex.get("raw_question", ex["input"]))
            overlap = len(q & t) / (len(q | t) + 1e-9) if (q or t) else 0.0
            out.append((overlap, ex))
        out.sort(key=lambda p: -p[0])
        return out

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        scored = self._scored(input)
        # One representative (nearest) per distinct answer first.
        seen, chosen = set(), []
        for _, ex in scored:
            if ex["target"] not in seen:
                seen.add(ex["target"])
                chosen.append(ex)
        # Fill with nearest remaining neighbors.
        for _, ex in scored:
            if len(chosen) >= self.max_demos:
                break
            if ex not in chosen:
                chosen.append(ex)
        return chosen[: self.max_demos]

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
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
