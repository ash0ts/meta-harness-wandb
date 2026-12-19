"""TF-IDF lexical-overlap retrieval memory.

Ranks training examples by cosine similarity of token TF-IDF vectors
against the query, then backfills the remaining character budget with
additional examples, prioritizing labels not yet represented.
"""

import json
import math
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
- Answer in exactly the same format as the example answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]", text.lower())


class TfidfOverlapMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 400):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []

    def _learn(self, batch_results: list[dict[str, Any]]) -> None:
        # Build IDF over training corpus (no LLM calls).
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(_tokens(ex.get("raw_question", ex["input"]))):
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._learn(batch_results)

    def _rank(self, input: str) -> list[float]:
        default = 1.0
        q = _tokens(input)
        qweights: dict[str, float] = {}
        for t in q:
            qweights[t] = qweights.get(t, 0.0) + 1.0
        qnorm = math.sqrt(sum((w * self._idf.get(t, default)) ** 2
                              for t, w in qweights.items())) or 1.0
        scores = []
        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            tweights: dict[str, float] = {}
            for t in _tokens(text):
                tweights[t] = tweights.get(t, 0.0) + 1.0
            tnorm = math.sqrt(sum((w * self._idf.get(t, default)) ** 2
                                   for t, w in tweights.items())) or 1.0
            dot = sum(w * self._idf.get(t, default) * qweights[t]
                      for t, w in tweights.items() if t in qweights)
            scores.append(dot / (qnorm * tnorm))
        return scores

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        scores = self._rank(input)
        order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
        chosen: list[dict[str, str]] = []
        used = 0
        seen_labels: set[str] = set()
        for i in order:
            ex = self.examples[i]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            cost = len(part) + 2
            if used + cost > MAX_CHARS:
                continue  # skip oversized, keep backfilling
            chosen.append(ex)
            used += cost
            seen_labels.add(ex["target"])
            if len(chosen) >= self.max_examples:
                break
        # Backfill: prioritize labels not yet represented.
        for i in order:
            ex = self.examples[i]
            if ex in chosen or ex["target"] in seen_labels:
                continue
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            cost = len(part) + 2
            if used + cost > MAX_CHARS:
                continue
            chosen.append(ex)
            used += cost
            seen_labels.add(ex["target"])
        return chosen

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        sections = [
            f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            for ex in chosen
        ]
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(sections), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(chosen)}

    def get_context_length(self) -> int:
        return sum(len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 6
                   for ex in self.examples[-50:])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._idf = {}
