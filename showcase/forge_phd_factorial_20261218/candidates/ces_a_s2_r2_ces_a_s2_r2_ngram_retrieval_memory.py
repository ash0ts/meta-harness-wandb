"""N-gram similarity retrieval memory.

Stores all training examples; at predict time retrieves the top-k most
similar past examples by character n-gram cosine-like overlap and uses
them as demonstrations. Domain-agnostic, stdlib only.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 20

PROMPT = """Solve the problem below based on the most similar examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str, n: int = 3) -> Counter:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    grams = Counter()
    for i in range(max(1, len(clean) - n + 1)):
        grams[clean[i : i + n]] += 1
    # also unigrams for word-level signal
    for w in re.findall(r"\w+", clean):
        grams[f"W:{w}"] += 1
    return grams


def _sim(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) < len(b) else (b, a)
    dot = sum(v * big.get(k, 0) for k, v in small.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb + 1e-9)


class NgramRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cache: dict[int, Counter] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"q": q, "t": r["ground_truth"]}
            self.examples.append(ex)
            self._cache[id(ex)] = _tokens(q)

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qtok = _tokens(input)
        scored = [
            (_sim(qtok, self._cache.get(i, _tokens(e["q"]))), idx)
            for idx, e in enumerate(self.examples)
            for i in [id(e)]
        ]
        scored.sort(key=lambda p: -p[0])
        return [self.examples[i] for _, i in scored[:TOP_K]]

    def _format(self, exs: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for e in exs:
            part = f"Q: {e['q']}\nA: {e['t']}"
            if total + len(part) > MAX_CHARS - 500:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        exs = self._retrieve(input)
        prompt = PROMPT.format(examples=self._format(exs), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def get_context_length(self) -> int:
        return len(self._format(self._retrieve("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._cache = {i: _tokens(e["q"]) for i, e in enumerate(self.examples)}
