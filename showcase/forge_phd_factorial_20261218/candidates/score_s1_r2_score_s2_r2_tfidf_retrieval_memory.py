"""TF-IDF weighted retrieval memory.

Builds an inverted index of training examples with IDF-weighted token vectors.
At predict time, retrieves the most similar examples by cosine similarity and
uses them as few-shot demonstrations, preferring one nearest example per
known label to keep the demonstration set label-balanced.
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


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = 8) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.n_docs = 0

    def _idf(self, tok: str) -> float:
        return math.log((1.0 + self.n_docs) / (1.0 + self.df.get(tok, 0))) + 1.0

    def _vec(self, tf: dict[str, int]) -> dict[str, float]:
        v = {t: c * self._idf(t) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def _sim(self, a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(w * b.get(t, 0.0) for t, w in a.items())

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            tf: dict[str, int] = {}
            for t in _tokens(q):
                tf[t] = tf.get(t, 0) + 1
            self.examples.append({"input": r["input"], "target": r["ground_truth"],
                                  "raw_question": q})
            self.doc_tf.append(tf)
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
            self.n_docs += 1

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qtf: dict[str, int] = {}
        for t in _tokens(query):
            qtf[t] = qtf.get(t, 0) + 1
        qvec = self._vec(qtf)
        scored = []
        for i, tf in enumerate(self.doc_tf):
            scored.append((self._sim(qvec, self._vec(tf)), i))
        scored.sort(key=lambda x: -x[0])
        chosen: list[int] = []
        seen_labels: set[str] = set()
        # First pass: one per label, nearest first.
        for _, i in scored:
            lab = self.examples[i]["target"]
            if lab not in seen_labels:
                seen_labels.add(lab)
                chosen.append(i)
            if len(chosen) >= self.top_k:
                break
        # Second pass: fill remaining slots by score.
        for _, i in scored:
            if len(chosen) >= self.top_k:
                break
            if i not in chosen:
                chosen.append(i)
        return [self.examples[i] for i in chosen]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._retrieve(input)
        parts = []
        total = 0
        for ex in demos:
            part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return min(len("\n\n".join(
            f"Q: {e['raw_question']}\nA: {e['target']}" for e in self.examples
        )), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "doc_tf": self.doc_tf,
                           "df": self.df, "n_docs": self.n_docs})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tf = data.get("doc_tf", [])
        self.df = data.get("df", {})
        self.n_docs = data.get("n_docs", 0)
