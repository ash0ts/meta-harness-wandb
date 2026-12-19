"""Deduplicated coverage memory: stores unique examples only (exact and
near-duplicate filtering by token-set overlap), then retrieves a diverse
demonstration set using maximal-marginal-relevance-style selection that
balances relevance to the query against redundancy among chosen examples.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return {t for t in text.lower().split() if t.isalnum()}


class DiverseCoverageMemory(MemorySystem):
    """MMR-style diverse, deduplicated demonstration retrieval."""

    def __init__(self, llm: LLMCallable, max_select: int = 40,
                 lam: float = 0.7) -> None:
        super().__init__(llm)
        self.max_select = max_select
        self.lam = lam
        self.examples: list[dict[str, Any]] = []

    def _jaccard(self, a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _is_dup(self, toks: set[str]) -> bool:
        return any(self._jaccard(toks, e["tokens"]) >= 0.9
                   for e in self.examples)

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(input)
        scored = [
            (self._jaccard(q, e["tokens"]), i)
            for i, e in enumerate(self.examples)
        ]
        scored.sort(reverse=True)
        pool = [self.examples[i] for _, i in scored[: self.max_select * 2]]
        chosen: list[dict[str, Any]] = []
        remaining = list(pool)
        while remaining and len(chosen) < self.max_select:
            best, best_val = None, -1.0
            for e in remaining:
                rel = self._jaccard(q, e["tokens"])
                red = max((self._jaccard(e["tokens"], c["tokens"])
                           for c in chosen), default=0.0)
                val = self.lam * rel - (1 - self.lam) * red
                if val > best_val:
                    best, best_val = e, val
            chosen.append(best)
            remaining.remove(best)
        return chosen

    def _format(self, chosen: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for ex in chosen:
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(chosen), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(chosen)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            toks = _tokens(q)
            if self._is_dup(toks):
                continue
            self.examples.append({
                "question": q,
                "target": r["ground_truth"],
                "tokens": toks,
            })

    def get_context_length(self) -> int:
        return len(self._format(self._select(""))) if self.examples else 0

    def get_state(self) -> str:
        slim = [
            {"question": e["question"], "target": e["target"]}
            for e in self.examples
        ]
        return json.dumps({"examples": slim})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = [
            {
                "question": e["question"],
                "target": e["target"],
                "tokens": _tokens(e["question"]),
            }
            for e in data.get("examples", [])
        ]
