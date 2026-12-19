"""kNN TF-IDF Memory - retrieve the most similar training examples per query.

Builds a token-frequency index over training examples during learning
(pure stdlib), then at predict time selects the top-k examples most
similar to the input via TF-IDF cosine similarity. No LLM calls in
learning; exactly one LLM call at prediction.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 24

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())


class KnnTfidfMemory(MemorySystem):
    """Retrieve the k nearest training examples for each query."""

    def __init__(self, llm: LLMCallable, max_examples: int = 200) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.doc_freq: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []

    def _index(self, text: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in _tokens(text):
            counts[t] = counts.get(t, 0) + 1
        return counts

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            counts = self._index(ex.get("raw_question", ex["input"]))
            self.tf.append(counts)
            for t in counts:
                self.doc_freq[t] = self.doc_freq.get(t, 0) + 1

    def _similar(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q_counts = self._index(input)
        n_docs = len(self.examples)
        idf = {t: math.log((n_docs + 1) / (df + 1)) + 1.0
               for t, df in self.doc_freq.items()}
        q_vec = {t: c * idf.get(t, 1.0) for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored = []
        for i, counts in enumerate(self.tf):
            d_vec = {t: c * idf.get(t, 1.0) for t, c in counts.items()}
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            scored.append((dot / (q_norm * d_norm), i))
        scored.sort(reverse=True)
        picked = []
        total = 0
        for _, i in scored[:TOP_K]:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            picked.append(ex)
            total += len(part) + 2
        return picked

    def _format(self, picked: list[dict[str, str]]) -> str:
        parts = []
        for ex in picked:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        picked = self._similar(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(picked), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(picked)}

    def get_context_length(self) -> int:
        return len(self._format(self._similar("sample query")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = []
        self.doc_freq = {}
        self.tf = []
        self.learn_from_batch(
            [{"input": e["input"], "ground_truth": e["target"],
              **({"raw_question": e["raw_question"]}
                 if "raw_question" in e else {})}
             for e in data.get("examples", [])])
