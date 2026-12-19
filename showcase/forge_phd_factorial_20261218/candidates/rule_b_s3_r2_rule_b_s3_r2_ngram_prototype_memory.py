"""Character n-gram overlap retrieval with per-label prototype summaries.

Scores training examples by Jaccard-style character n-gram overlap with the
query (script-agnostic, robust for non-whitespace text), then fills the
remaining character budget with additional examples prioritizing labels not
yet represented in the prompt. Also injects a compact label inventory.
"""

import json
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 4
PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set[str]:
    t = re.sub(r"\s+", " ", text.strip().lower())
    if len(t) < N:
        return {t} if t else set()
    return {t[i:i + N] for i in range(len(t) - N + 1)}


class NgramPrototypeMemory(MemorySystem):
    """Character n-gram overlap retrieval with prototype label backfill."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._grams: list[set[str]] = []

    def _index(self) -> None:
        self._grams = [_ngrams(e.get("raw_question", e["input"])) for e in self.examples]

    def _score(self, qg: set[str]) -> list[float]:
        scores = []
        for g in self._grams:
            if not g or not qg:
                scores.append(0.0)
                continue
            inter = len(qg & g)
            scores.append(inter / (len(qg) + len(g) - inter))
        return scores

    def _label_inventory(self) -> str:
        c = Counter(e["target"] for e in self.examples)
        inv = ", ".join(f"{k}({v})" for k, v in c.most_common())
        return f"Possible answers (answer must match one exactly):\n{inv}\n"

    def _format(self, chosen: list[int], header: str) -> str:
        parts, total = [], len(header)
        for i in chosen:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return (header + "\n\n" if header else "") + "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if self.examples:
            if not self._grams:
                self._index()
            qg = _ngrams(input)
            scores = self._score(qg)
            order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
            top = order[:20]
            seen = {self.examples[i]["target"] for i in top}
            chosen = list(top)
            for i in order[20:]:
                lab = self.examples[i]["target"]
                if lab not in seen:
                    seen.add(lab)
                    chosen.append(i)
            for i in order[20:]:
                if i not in chosen:
                    chosen.append(i)
            examples_section = self._format(chosen, self._label_inventory())
        else:
            examples_section = ""
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return len(self._format(list(range(len(self.examples))), self._label_inventory()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._grams = []
        self._index()
