"""BM25 retrieval memory with discriminative-term weighting.

Uses Okapi BM25 (stdlib only) to retrieve training examples most similar to the
input, computed against learned average document length and term frequencies.
Retrieved examples are ordered BM25-first, then remaining character budget is
backfilled with examples whose labels are not yet represented in the prompt.
No LLM calls in learn_from_batch.
"""

import json
import math
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class Bm25HardnegMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(llm)
        self.k1 = k1
        self.b = b
        self.examples: list[dict[str, str]] = []
        self.tfs: list[Counter] = []
        self.avgdl: float = 1.0
        self.n: int = 0

    def _toks(self, text: str) -> list[str]:
        return text.lower().split()

    def _rebuild(self) -> None:
        self.tfs = [
            Counter(self._toks(e.get("raw_question", e["input"]))) for e in self.examples
        ]
        self.n = len(self.examples)
        lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(lens) / len(lens)) if lens else 1.0

    def _score(self, input: str) -> list[float]:
        q = self._toks(input)
        scores = []
        for tf in self.tfs:
            dl = sum(tf.values())
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += (f * (self.k1 + 1)) / denom
            scores.append(s)
        return scores

    def _part(self, ex: dict[str, str]) -> str:
        return f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"

    def _build_prompt(self, input: str) -> str:
        if not self.examples:
            return PROMPT_TEMPLATE.format(examples_section="", input=input)
        scores = self._score(input)
        order = sorted(range(self.n), key=lambda i: -scores[i])
        parts: list[str] = []
        total = 0
        labels: set[str] = set()
        chosen: set[int] = set()
        for i in order:
            part = self._part(self.examples[i])
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            labels.add(str(self.examples[i]["target"]))
            chosen.add(i)
        # Backfill remaining budget with unseen-label examples first.
        for i in order:
            if i in chosen:
                continue
            if str(self.examples[i]["target"]) in labels:
                continue
            part = self._part(self.examples[i])
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            labels.add(str(self.examples[i]["target"]))
            chosen.add(i)
        return PROMPT_TEMPLATE.format(examples_section="\n\n".join(parts), input=input)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._build_prompt(input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return min(MAX_CHARS, sum(len(self._part(e)) + 2 for e in self.examples))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._rebuild()
