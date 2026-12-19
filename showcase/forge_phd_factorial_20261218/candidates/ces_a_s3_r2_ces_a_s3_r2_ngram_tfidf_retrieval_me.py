"""Character n-gram TF-IDF cosine retrieval memory.

Stores training examples; at predict time retrieves the most similar
examples by character n-gram TF-IDF cosine similarity and injects them
as demonstrations. Character n-grams are robust for both CJK text and
symbol-heavy strings.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
N = 3
TOP_K = 20

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> Counter:
    text = re.sub(r"\s+", " ", text.strip().lower())
    grams = Counter()
    if len(text) < N:
        if text:
            grams[text] += 1
        return grams
    for i in range(len(text) - N + 1):
        grams[text[i : i + N]] += 1
    return grams


class NgramTfidfRetrievalMemory(MemorySystem):
    """Retrieve nearest training examples via char n-gram TF-IDF cosine."""

    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self._doc_grams: list[Counter] = []
        self._idf: dict[str, float] = {}
        self._doc_vecs: list[dict[str, float]] = []

    def _rebuild_index(self) -> None:
        df: Counter = Counter()
        self._doc_grams = []
        for ex in self.examples:
            grams = _ngrams(ex.get("raw_question", ex["input"]))
            self._doc_grams.append(grams)
            for g in grams:
                df[g] += 1
        n_docs = max(1, len(self.examples))
        self._idf = {g: math.log((n_docs + 1) / (c + 1)) + 1.0 for g, c in df.items()}
        self._doc_vecs = []
        for grams in self._doc_grams:
            vec = {g: (1.0 + math.log(c)) * self._idf.get(g, 1.0) for g, c in grams.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs.append({g: v / norm for g, v in vec.items()})

    def _retrieve(self, input: str, k: int) -> list[dict[str, str]]:
        if not self._doc_vecs:
            return []
        qgrams = _ngrams(input)
        qvec = {g: (1.0 + math.log(c)) * self._idf.get(g, 1.0) for g, c in qgrams.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {g: v / qnorm for g, v in qvec.items()}
        scores = []
        for idx, vec in enumerate(self._doc_vecs):
            small, large = (qvec, vec) if len(qvec) < len(vec) else (vec, qvec)
            score = sum(v * large.get(g, 0.0) for g, v in small.items())
            scores.append((score, idx))
        scores.sort(key=lambda t: (-t[0], t[1]))
        return [self.examples[i] for _, i in scores[:k]]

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
        chosen = self._retrieve(input, self.top_k)
        section = self._format_examples(chosen)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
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
        chosen = self._retrieve("", min(self.top_k, len(self.examples)))
        return len(self._format_examples(chosen))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
