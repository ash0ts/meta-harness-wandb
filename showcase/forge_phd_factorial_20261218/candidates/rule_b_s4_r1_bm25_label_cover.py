"""BM25-style lexical retrieval with label-coverage prioritization.

Scores training examples against the query with a BM25-like term weighting
(k1/b parameters fixed), then blends score with a bonus for examples whose
label is underrepresented in the current prompt, maximizing label coverage
within the character budget.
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


class Bm25LabelCover(MemorySystem):
    """BM25 retrieval combined with label-coverage-aware selection."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.tf: list[dict[str, int]] = []
        self.dl: list[int] = []
        self.df: dict[str, int] = {}
        self.avgdl = 1.0

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            toks = _tokenize(ex.get("raw_question", ex["input"]))
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            self.dl.append(len(toks))
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1
        if self.dl:
            self.avgdl = sum(self.dl) / len(self.dl)

    def _bm25(self, i: int, qtoks: list[str]) -> float:
        k1, b = 1.5, 0.75
        counts = self.tf[i]
        dl = self.dl[i]
        score = 0.0
        for t in qtoks:
            f = counts.get(t, 0)
            if not f:
                continue
            idf = math.log(1 + (len(self.examples) - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return score

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        qtoks = _tokenize(input)
        scores = [self._bm25(i, qtoks) for i in range(len(self.examples))]
        order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
        parts: list[str] = []
        used_chars = 0
        label_count: dict[str, int] = {}
        used: set[int] = set()
        # Pass 1: top BM25 matches.
        for i in order[: max(1, len(order) // 4)]:
            ex = self.examples[i]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            used_chars += len(part) + 2
            label_count[ex["target"]] = label_count.get(ex["target"], 0) + 1
            used.add(i)
        # Pass 2: backfill prioritizing least-represented labels.
        while True:
            best_i, best_key = None, None
            for i in order:
                if i in used:
                    continue
                ex = self.examples[i]
                key = (label_count.get(ex["target"], 0), -scores[i])
                if best_key is None or key < best_key:
                    best_i, best_key = i, key
            if best_i is None:
                break
            ex = self.examples[best_i]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                used.add(best_i)
                if len(used) >= len(self.examples):
                    break
                continue
            parts.append(part)
            used_chars += len(part) + 2
            label_count[ex["target"]] = label_count.get(ex["target"], 0) + 1
            used.add(best_i)
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "tf": self.tf, "dl": self.dl, "df": self.df})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.tf = data.get("tf", [])
        self.dl = data.get("dl", [])
        self.df = data.get("df", {})
        self.avgdl = (sum(self.dl) / len(self.dl)) if self.dl else 1.0
