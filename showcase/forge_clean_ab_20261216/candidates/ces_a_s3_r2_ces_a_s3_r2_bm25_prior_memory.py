"""BM25 lexical retrieval memory with label-prior summary.

Ranks stored examples against the query with a BM25-like score over
character n-grams, and additionally injects label prior statistics
(counts of each target in memory) so the model is calibrated toward
the observed answer distribution.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 2
TOP_K = 16
K1 = 1.5
B = 0.75

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{prior_section}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Consider the answer frequency statistics when choosing your answer
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _grams(text: str) -> Counter:
    text = re.sub(r"\s+", " ", text.strip().lower())
    grams = Counter()
    if len(text) < N:
        if text:
            grams[text] += 1
        return grams
    for i in range(len(text) - N + 1):
        grams[text[i : i + N]] += 1
    return grams


class Bm25PriorMemory(MemorySystem):
    """BM25 n-gram retrieval plus label-prior summary injection."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self._doc_grams: list[Counter] = []
        self._avgdl = 1.0
        self._df: Counter = Counter()
        self._label_counts: Counter = Counter()

    def _rebuild_index(self) -> None:
        self._doc_grams = [ _grams(e.get("raw_question", e["input"])) for e in self.examples ]
        self._df = Counter()
        for g in self._doc_grams:
            for term in g:
                self._df[term] += 1
        lens = [sum(g.values()) for g in self._doc_grams]
        self._avgdl = (sum(lens) / len(lens)) if lens else 1.0
        self._label_counts = Counter(e["target"] for e in self.examples)

    def _score(self, qgrams: Counter, idx: int) -> float:
        doc = self._doc_grams[idx]
        dl = sum(doc.values()) or 1
        n_docs = max(1, len(self._doc_grams))
        s = 0.0
        for term, qf in qgrams.items():
            if term not in doc:
                continue
            idf = math.log((n_docs - self._df[term] + 0.5) / (self._df[term] + 0.5) + 1.0)
            tf = doc[term]
            s += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * dl / self._avgdl))
        return s

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qgrams = _grams(input)
        scored = sorted(
            ((self._score(qgrams, i), i) for i in range(len(self.examples))),
            key=lambda t: (-t[0], t[1]),
        )
        return [self.examples[i] for _, i in scored[: self.top_k]]

    def _prior_section(self) -> str:
        if not self._label_counts:
            return ""
        total = sum(self._label_counts.values())
        items = sorted(self._label_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        parts = [f"{lab} ({cnt}/{total})" for lab, cnt in items]
        return "Answer frequency in the training data:\n" + ", ".join(parts)

    def _format_examples(self, chosen: list[dict[str, str]]) -> str:
        parts = []
        total = 0
        for ex in chosen:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._format_examples(self._retrieve(input))
        prompt = PROMPT_TEMPLATE.format(
            prior_section=self._prior_section(),
            examples_section=section,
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
        self._rebuild_index()

    def get_context_length(self) -> int:
        chosen = self._retrieve("")
        return len(self._format_examples(chosen))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
