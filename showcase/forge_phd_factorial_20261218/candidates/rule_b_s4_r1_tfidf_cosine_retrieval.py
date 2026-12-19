"""TF-IDF cosine similarity retrieval memory.

Indexes training examples with a pure-stdlib TF-IDF vectorizer. At predict
time, ranks examples by cosine similarity to the query and fills the
remaining character budget with examples of labels not yet represented.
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
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())


class TfidfCosineRetrieval(MemorySystem):
    """Retrieves the most lexically similar training examples via TF-IDF."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.df: dict[str, int] = {}
        self.N = 0

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            toks = set(_tokenize(ex.get("raw_question", ex["input"])))
            self.N += 1
            for t in toks:
                self.df[t] = self.df.get(t, 0) + 1

    def _idf(self, token: str) -> float:
        return math.log((self.N + 1) / (self.df.get(token, 0) + 1)) + 1.0

    def _vectorize(self, text: str) -> dict[str, float]:
        counts: dict[str, int] = {}
        for t in _tokenize(text):
            counts[t] = counts.get(t, 0) + 1
        return {t: (1 + math.log(c)) * self._idf(t) for t, c in counts.items()}

    def _rank(self, input: str) -> list[dict[str, str]]:
        qv = self._vectorize(input)
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for ex in self.examples:
            ev = self._vectorize(ex.get("raw_question", ex["input"]))
            enorm = math.sqrt(sum(v * v for v in ev.values())) or 1.0
            dot = sum(v * ev.get(t, 0.0) for t, v in qv.items())
            scored.append((dot / (qnorm * enorm), ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored]

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        ranked = self._rank(input)
        parts: list[str] = []
        used_chars = 0
        seen_labels: set[str] = set()
        used_idx: set[int] = set()
        # First pass: top similar examples.
        for i, ex in enumerate(ranked):
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            used_chars += len(part) + 2
            seen_labels.add(ex["target"])
            used_idx.add(i)
        # Backfill: prioritize unseen labels, then any remaining.
        for priority_seen in (False, True):
            for i, ex in enumerate(ranked):
                if i in used_idx or (ex["target"] in seen_labels) == priority_seen:
                    continue
                part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
                if used_chars + len(part) + 2 > MAX_CHARS:
                    continue
                parts.append(part)
                used_chars += len(part) + 2
                seen_labels.add(ex["target"])
                used_idx.add(i)
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "df": self.df, "N": self.N})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.df = data.get("df", {})
        self.N = data.get("N", 0)
