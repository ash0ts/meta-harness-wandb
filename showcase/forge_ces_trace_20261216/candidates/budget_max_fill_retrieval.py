"""Budget-maximizing hybrid retrieval memory.

Ranks stored examples with a hybrid Unicode word + character-bigram TF-IDF
score (works for spaced Latin text, symbol-dense strings, and unspaced
non-ASCII scripts), then fills the context budget toward MAX_CHARS instead
of stopping at a small k. Most-similar examples are placed closest to the
query. A canonical answer-value list is always injected.
"""

from json import dumps, loads
from math import log, sqrt
from re import compile as _compile
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
WORD_RE = _compile(r"[A-Za-z0-9]+|[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\s]")

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- If applicable, prefer answer values from the known answer list
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _features(s: str) -> dict:
    s = s.lower()
    tf = {}
    for w in WORD_RE.findall(s):
        tf[w] = tf.get(w, 0) + 1
    for i in range(len(s) - 1):
        g = "b:" + s[i : i + 2]
        tf[g] = tf.get(g, 0) + 1
    return tf


class BudgetMaxFillRetrieval(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples = []
        self._df = {}
        self._cache = []

    def _rebuild(self) -> None:
        self._df = {}
        for ex in self.examples:
            for t in _features(ex.get("raw_question", ex["input"])):
                self._df[t] = self._df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._cache = []
        for ex in self.examples:
            tf = _features(ex.get("raw_question", ex["input"]))
            w = {}
            for t, c in tf.items():
                idf = log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0
                w[t] = c * idf
            norm = sqrt(sum(v * v for v in w.values())) or 1.0
            self._cache.append((w, norm))

    def _rank(self, query: str) -> list:
        if not self.examples:
            return []
        qf = _features(query)
        n = len(self.examples)
        qw = {}
        for t, c in qf.items():
            idf = log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0
            qw[t] = c * idf
        qnorm = sqrt(sum(v * v for v in qw.values())) or 1.0
        scores = []
        for w, norm in self._cache:
            dot = sum(v * qw[t] for t, v in w.items() if t in qw)
            scores.append(dot / (norm * qnorm))
        return sorted(range(len(self.examples)), key=lambda i: -scores[i])

    def _examples_section(self, query: str, budget: int) -> str:
        if not self.examples:
            return ""
        order = self._rank(query)
        parts = []
        total = 0
        for idx in order:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            part = "Q: " + q + "\nA: " + ex["target"]
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            if total >= budget:
                break
        parts.reverse()  # most similar closest to the query
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple:
        labels = sorted(set(ex["target"] for ex in self.examples))
        label_line = "Known answer values: " + " | ".join(labels)
        reserve = len(input) + len(label_line) + 900
        budget = max(0, min(MAX_CHARS - reserve, MAX_CHARS - 1200))
        section = self._examples_section(input, budget)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        if len(prompt) + len(label_line) + 2 <= MAX_CHARS:
            prompt = prompt.replace(
                "**Problem:**", label_line + "\n\n**Problem:**", 1
            )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild()

    def get_context_length(self) -> int:
        return len(self._examples_section("", MAX_CHARS))

    def get_state(self) -> str:
        return dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self._rebuild()
