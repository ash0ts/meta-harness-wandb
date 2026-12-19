"""TF-IDF kNN retrieval memory with label vocabulary constraint.

Learns (example, target) pairs, builds an inverted index with IDF weights,
retrieves the top-k most similar training examples for a query, and injects
them along with the full set of observed target strings, instructing the
model to answer using exactly one of the observed target formats.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 12

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Known valid answers (choose exactly one of these strings, copying its exact formatting):**
{label_list}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Your final_answer MUST be exactly one of the known valid answers above, copied verbatim including any delimiters or markers, unless none fits

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class TfidfKnnLabelVocabMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.targets: list[str] = []
        self._df: Counter = Counter()
        self._n_docs = 0

    def _index(self, text: str) -> dict[str, int]:
        return dict(Counter(_tokens(text)))

    def _idf(self, term: str) -> float:
        return math.log((self._n_docs + 1) / (self._df.get(term, 0) + 1)) + 1.0

    def _score(self, query_index: dict[str, int], doc_index: dict[str, int]) -> float:
        qn = sum(v * v for v in query_index.values()) or 1.0
        dn = sum(v * v for v in doc_index.values()) or 1.0
        s = 0.0
        for term, qv in query_index.items():
            if term in doc_index:
                s += qv * doc_index[term] * self._idf(term) ** 2
        return s / math.sqrt(qn * dn)

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qi = self._index(input)
        scored = []
        for ex in self.examples:
            di = self._index(ex.get("raw_question", ex["input"]))
            scored.append((self._score(qi, di), ex))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [ex for _, ex in scored[: self.top_k]]

    def _format_examples(self, chosen: list[dict[str, str]]) -> str:
        parts = []
        total = 0
        for ex in chosen:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 4000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._retrieve(input)
        examples_section = self._format_examples(chosen)
        label_list = "\n".join(f"- {t}" for t in self.targets)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            label_list=label_list,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            if r["ground_truth"] not in self.targets:
                self.targets.append(r["ground_truth"])
            doc = self._index(ex.get("raw_question", ex["input"]))
            for term in doc:
                self._df[term] += 1
            self._n_docs += 1

    def get_context_length(self) -> int:
        return len(self._format_examples(self._retrieve("") if self.examples else []))

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "targets": self.targets,
             "df": dict(self._df), "n_docs": self._n_docs}
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.targets = data.get("targets", [])
        self._df = Counter(data.get("df", {}))
        self._n_docs = data.get("n_docs", 0)
