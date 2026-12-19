"""MMR diversity retrieval memory.

Retrieves demonstrations greedily by maximal marginal relevance: each pick
maximizes query similarity minus redundancy with already-selected examples,
using Jaccard overlap on token sets. Backfills remaining character budget
prioritizing labels not yet represented.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 24
LAMBDA = 0.7

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class MmrDiversityRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.toks: list[set[str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.toks.append(_tokens(ex.get("raw_question", ex["input"])))

    def _rank(self, q: set[str]) -> list[int]:
        n = len(self.examples)
        if n == 0:
            return []
        rel = {i: _jaccard(q, self.toks[i]) for i in range(n)}
        selected: list[int] = []
        pool = set(range(n))
        first = max(pool, key=lambda i: (rel[i], -i))
        selected.append(first)
        pool.discard(first)
        while pool and len(selected) < TOP_K:
            best, best_score = None, None
            for i in sorted(pool):
                red = max(_jaccard(self.toks[i], self.toks[j])
                          for j in selected)
                score = LAMBDA * rel[i] - (1 - LAMBDA) * red
                if best_score is None or score > best_score:
                    best, best_score = i, score
            selected.append(best)
            pool.discard(best)
        return selected

    def _build_prompt(self, input: str) -> str:
        overhead = len(
            PROMPT_TEMPLATE.format(examples_section="", input=input)
        ) + 200
        budget = max(0, MAX_CHARS - overhead)
        q = _tokens(input)
        ranked_ids = self._rank(q)
        seen_labels = {self.examples[i]["target"] for i in ranked_ids}
        parts: list[str] = []
        chosen: set[int] = set(ranked_ids)

        def add(i: int) -> None:
            nonlocal budget
            ex = self.examples[i]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if len(part) > budget:
                return
            parts.append(part)
            budget -= len(part) + 2
            chosen.add(i)

        for i in ranked_ids:
            add(i)
        missing = [i for i, e in enumerate(self.examples)
                   if e["target"] not in seen_labels]
        rest = [i for i, e in enumerate(self.examples)
                if e["target"] in seen_labels]
        for i in missing + rest:
            if budget <= 0:
                break
            if i not in chosen:
                add(i)
        return PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(parts), input=input
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._build_prompt(input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._build_prompt(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.toks = [_tokens(e.get("raw_question", e["input"]))
                     for e in self.examples]