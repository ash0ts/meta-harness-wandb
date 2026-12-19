"""Diversity-Stratified Memory.

Instead of taking the last N examples, it selects a maximally diverse, coverage-
maximizing subset via greedy farthest-point selection over character n-gram
vectors. This avoids redundancy, keeps prompts compact, and covers the full
input space, improving few-shot generalization.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 4
BUDGET = 40

PROMPT = """Solve the problem below based on the diverse examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set[str]:
    t = text.strip().lower()
    return {t[i:i + N] for i in range(len(t) - N + 1)}


class DiversityStratifiedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, budget: int = BUDGET):
        super().__init__(llm)
        self.budget = budget
        self.examples: list[dict[str, str]] = []
        self.selected: list[dict[str, str]] = []

    def _reselect(self) -> None:
        """Greedy farthest-point selection for maximum coverage diversity."""
        if not self.examples:
            self.selected = []
            return
        pool = [dict(e, _g=_ngrams(e["q"])) for e in self.examples]
        selected = [pool[0]]
        pool = pool[1:]
        while pool and len(selected) < self.budget:
            best, best_score = None, -1
            for i, cand in enumerate(pool):
                score = min(
                    (len(cand["_g"] ^ s["_g"]) / (len(cand["_g"] | s["_g"]) or 1))
                    for s in selected
                )
                if score > best_score:
                    best, best_score = i, score
            chosen = pool.pop(best)
            selected.append(chosen)
        self.selected = [{"q": e["q"], "a": e["a"]} for e in selected]

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({"q": q, "a": r["ground_truth"]})
        self._reselect()

    def _format(self) -> str:
        parts, total = [], 0
        for ex in self.selected:
            part = f"Q: {ex['q']}\nA: {ex['a']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._format(), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(self.selected),
        }

    def get_context_length(self) -> int:
        return len(self._format())

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "selected": self.selected})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.selected = data.get("selected", [])
