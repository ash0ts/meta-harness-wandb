"""Lexical kNN Memory - retrieve training examples most lexically similar
to the test input, then backfill remaining char budget with diverse examples.

Mechanism: token-set overlap scoring (domain-agnostic), top-k retrieval, then
budget backfill prioritizing labels not yet represented in the prompt.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 40

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class LexicalKnnMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []

    def _score(self, input_tokens: set[str], ex: dict[str, str]) -> float:
        q = ex.get("raw_question", ex["input"])
        toks = _tokens(q)
        if not toks or not input_tokens:
            return 0.0
        overlap = len(input_tokens & toks)
        return overlap / (math.sqrt(len(input_tokens)) * math.sqrt(len(toks)))

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        itoks = _tokens(input)
        ranked = sorted(
            self.examples,
            key=lambda e: self._score(itoks, e),
            reverse=True,
        )
        selected: list[dict[str, str]] = []
        used_chars = 0
        seen_labels: set[str] = set()
        budget = MAX_CHARS

        def part_len(ex: dict[str, str]) -> int:
            q = ex.get("raw_question", ex["input"])
            return len(f"Q: {q}\nA: {ex['target']}") + 2

        # Phase 1: top-k most similar.
        for ex in ranked[: self.top_k]:
            n = part_len(ex)
            if used_chars + n > budget:
                continue
            selected.append(ex)
            used_chars += n
            seen_labels.add(ex["target"])

        # Phase 2: backfill unused budget, prioritizing new labels.
        for ex in ranked:
            if len(selected) >= len(self.examples):
                break
            if ex in selected:
                continue
            n = part_len(ex)
            if used_chars + n > budget:
                continue
            if ex["target"] in seen_labels:
                # only take extra same-label examples if plenty of budget left
                if used_chars + n > budget * 0.85:
                    continue
            selected.append(ex)
            used_chars += n
            seen_labels.add(ex["target"])
        return selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        parts = []
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_selected": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len("\n\n".join(
            f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            for e in self.examples[-1:]
        ))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
