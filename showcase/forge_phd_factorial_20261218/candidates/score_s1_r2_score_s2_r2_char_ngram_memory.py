"""Character n-gram voted retrieval memory.

Indexes training examples by character 3-gram and 4-gram profiles, which are
robust to word variants, typos, and morphology. At predict time, each n-gram
of the query casts weighted votes for the examples containing it; the top
voted examples become demonstrations, ordered with correct labels first to
provide a consistent answer ordering bias.
"""

import json
import re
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


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower())


def _ngrams(text: str, n: int) -> set[str]:
    s = " %s " % _norm(text)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class CharNgramMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = 10) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.index: dict[str, list[int]] = {}

    def _add(self, i: int, text: str) -> None:
        grams = _ngrams(text, 3) | _ngrams(text, 4)
        for g in grams:
            self.index.setdefault(g, []).append(i)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            i = len(self.examples)
            self.examples.append({"input": r["input"], "target": r["ground_truth"],
                                  "raw_question": q})
            self._add(i, q)

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        grams = _ngrams(query, 3) | _ngrams(query, 4)
        votes: dict[int, float] = {}
        for g in grams:
            posters = self.index.get(g, [])
            w = 1.0 / (1 + len(posters))
            for i in posters:
                votes[i] = votes.get(i, 0.0) + w
        if not votes:
            return self.examples[: self.top_k]
        ranked = sorted(votes.items(), key=lambda x: -x[1])[: self.top_k]
        picked = [self.examples[i] for i, _ in ranked]
        # Order: examples whose label matches the plurality vote first.
        top_label = picked[0]["target"]
        picked.sort(key=lambda e: 0 if e["target"] == top_label else 1)
        return picked

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._retrieve(input)
        parts, total = [], 0
        for ex in demos:
            part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        prompt = PROMPT_TEMPLATE.format(examples_section="\n\n".join(parts),
                                       input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return min(len(self.examples) * 200, MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "index": self.index})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.index = data.get("index", {})
