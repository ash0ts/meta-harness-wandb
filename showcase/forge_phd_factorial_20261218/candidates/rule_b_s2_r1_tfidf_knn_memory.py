"""TF-IDF kNN Memory - retrieve nearest training examples per query."""

import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfIdfKnnMemory(MemorySystem):
    """Rank training examples by TF-IDF cosine similarity to the query."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._df: Counter = Counter()
        self._dirty = True
        self._idf: dict[str, float] = {}

    def _rebuild(self) -> None:
        self._df = Counter()
        for ex in self.examples:
            for t in set(_tokens(ex.get("raw_question", ex["input"]))):
                self._df[t] += 1
        n = max(1, len(self.examples))
        self._idf = {t: math.log(n / df) + 1.0 for t, df in self._df.items()}
        self._dirty = False

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(t for t in tokens if t in self._idf)
        if not tf:
            tf = Counter(tokens)
        return {t: c * self._idf.get(t, 1.0) for t, c in tf.items()}

    def _rank(self, input: str) -> list[dict[str, Any]]:
        if self._dirty:
            self._rebuild()
        qv = self._vec(_tokens(input))
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for ex in self.examples:
            tv = self._vec(_tokens(ex.get("raw_question", ex["input"])))
            tn = math.sqrt(sum(v * v for v in tv.values())) or 1.0
            dot = sum(v * qv.get(t, 0.0) for t, v in tv.items())
            scored.append((dot / (qn * tn), ex))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [ex for _, ex in scored]

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        ranked = self._rank(input)
        parts: list[str] = []
        used_chars = 0
        seen_labels: set[str] = set()
        chosen: list[dict[str, Any]] = []
        for ex in ranked:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append((part, ex["target"]))
            used_chars += len(part) + 2
            seen_labels.add(ex["target"])
            if len(chosen) >= 60:
                break
        # Backfill: prioritize labels not yet represented.
        for ex in ranked:
            if len(chosen) >= 60:
                break
            if ex["target"] in seen_labels:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append((part, ex["target"]))
            used_chars += len(part) + 2
            seen_labels.add(ex["target"])
        return "\n\n".join(p for p, _ in chosen)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt[:MAX_CHARS + 2000])
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex: dict[str, Any] = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._dirty = True

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._dirty = True
