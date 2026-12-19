"""TF-IDF kNN Memory - retrieve training examples most similar to the query.

Builds a stdlib-only TF-IDF index over training examples during
learn_from_batch (no LLM calls), then at predict time retrieves the
top-k most similar examples as few-shot demonstrations.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class TfidfKnnMemory(MemorySystem):
    """Memory that retrieves the k most similar stored examples per query."""

    def __init__(self, llm: LLMCallable, top_k: int = 16) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        n = len(self.examples)
        if n == 0:
            self.idf = {}
            return
        self.idf = {
            t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in self.df.items()
        }

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        vec: dict[str, float] = {}
        for t, c in tf.items():
            vec[t] = c * self.idf.get(t, 1.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            tf: dict[str, int] = {}
            for t in _tokenize(ex.get("raw_question", ex["input"])):
                tf[t] = tf.get(t, 0) + 1
            self.doc_tf.append(tf)
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
        self._rebuild_idf()

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q_vec = self._vec(_tokenize(input))
        scores: list[tuple[float, int]] = []
        for idx, tf in enumerate(self.doc_tf):
            s = 0.0
            for t, w in q_vec.items():
                c = tf.get(t, 0)
                if c:
                    idf = self.idf.get(t, 1.0)
                    s += w * c * idf
            scores.append((s, idx))
        scores.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, idx in scores[: self.top_k]:
            if s <= 0.0:
                continue
            out.append(self.examples[idx])
        if not out:
            out = self.examples[-self.top_k :]
        return out

    def _format_examples(self, exs: list[dict[str, str]]) -> str:
        parts = []
        total = 0
        for ex in exs:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        exs = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(exs), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return len(self._format_examples(self._retrieve(self.examples[-1]["input"])))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tf = []
        self.df = {}
        for ex in self.examples:
            tf: dict[str, int] = {}
            for t in _tokenize(ex.get("raw_question", ex["input"])):
                tf[t] = tf.get(t, 0) + 1
            self.doc_tf.append(tf)
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
        self._rebuild_idf()
