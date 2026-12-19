"""Character n-gram cosine retrieval memory.

Indexes training examples by character trigram bags and retrieves the most
cosine-similar demonstrations for the query, then backfills the remaining
character budget with examples of labels not yet represented. Character
n-grams are script/language agnostic.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 24

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> dict[str, int]:
    t = re.sub(r"\s+", " ", text.strip().lower())
    counts: dict[str, int] = {}
    for i in range(len(t) - N + 1):
        g = t[i:i + N]
        counts[g] = counts.get(g, 0) + 1
    return counts


def _cos(a: dict[str, int], b: dict[str, int]) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb)


class CharNgramCosineMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.index: list[dict[str, int]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.index.append(_ngrams(ex.get("raw_question", ex["input"])))

    def _build_prompt(self, input: str) -> str:
        overhead = len(
            PROMPT_TEMPLATE.format(examples_section="", input=input)
        ) + 200
        budget = max(0, MAX_CHARS - overhead)
        q = _ngrams(input)
        scored = sorted(
            ((i, _cos(q, self.index[i])) for i in range(len(self.index))),
            key=lambda p: (-p[1], p[0]),
        )
        ranked_ids = [i for i, _ in scored[:TOP_K]]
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
        # Backfill: prioritize labels not yet represented, then the rest.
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
        self.index = [_ngrams(e.get("raw_question", e["input"]))
                      for e in self.examples]