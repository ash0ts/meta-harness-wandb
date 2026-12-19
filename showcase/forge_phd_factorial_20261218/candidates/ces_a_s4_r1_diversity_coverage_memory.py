"""Diversity-Coverage Memory - selects a maximally diverse demonstration subset.

During learning it stores all examples plus token statistics. At predict time it
greedy-selects demonstrations maximizing combined query-similarity and
vocabulary novelty (redundancy suppression), so each injected example adds new
information rather than repeating similar cases.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 15
NOVELTY_WEIGHT = 0.5

PROMPT_TEMPLATE = """Solve the problem below based on the diverse examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The examples cover a diverse range of known cases; follow their patterns
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class DiversityCoverageMemory(MemorySystem):
    """Greedy diverse subset selection of demonstrations per query."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tokens: list[set[str]] = []

    def _select(self, input: str) -> list[int]:
        if not self.examples:
            return []
        q = set(_tokens(input))
        n = len(self.examples)
        idf: dict[str, float] = {}
        df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in toks:
                df[t] = df.get(t, 0) + 1
        for t, c in df.items():
            idf[t] = math.log(n / (1 + c))
        sim = [sum(idf.get(t, 0.0) for t in (q & toks)) for toks in self.doc_tokens]
        max_sim = max(sim) or 1.0
        norm_sim = [s / max_sim for s in sim]

        chosen: list[int] = []
        covered: set[str] = set()
        remaining = set(range(n))
        while remaining and len(chosen) < self.top_k:
            best_i, best_score = None, -1.0
            for i in remaining:
                new_toks = self.doc_tokens[i] - covered
                novelty = sum(idf.get(t, 0.0) for t in new_toks)
                score = norm_sim[i] + NOVELTY_WEIGHT * novelty
                if score > best_score:
                    best_score, best_i = score, i
            if best_i is None:
                break
            chosen.append(best_i)
            covered |= self.doc_tokens[best_i]
            remaining.discard(best_i)
        return chosen

    def _format_examples(self, input: str) -> str:
        parts, total = [], 0
        for i in self._select(input):
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input), input=input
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
            self.doc_tokens.append(set(_tokens(ex.get("raw_question", ex["input"]))))

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tokens = [set(_tokens(e.get("raw_question", e["input"]))) for e in self.examples]
