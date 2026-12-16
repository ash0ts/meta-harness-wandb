"""Pseudo-relevance-feedback retrieval memory.

Two-pass retrieval: first rank stored examples against the raw query with a
hybrid Unicode word + char-bigram TF-IDF score; then expand the query with
the highest-weighted terms of the top-ranked examples and re-rank. This
improves recall when the query shares only indirect vocabulary with its
nearest neighbors (sparse singleton-label pools, unspaced non-ASCII
scripts). The full context budget is filled, most-similar nearest the query.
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


class PseudoFeedbackExpansionRetrieval(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples = []
        self._df = {}
        self._vecs = []

    def _rebuild(self) -> None:
        self._df = {}
        for ex in self.examples:
            for t in _features(ex.get("raw_question", ex["input"])):
                self._df[t] = self._df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._vecs = []
        for ex in self.examples:
            tf = _features(ex.get("raw_question", ex["input"]))
            w = {}
            for t, c in tf.items():
                w[t] = c * (log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0)
            self._vecs.append(w)

    def _idf(self, t: str) -> float:
        n = max(1, len(self.examples))
        return log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0

    def _scores(self, qw: dict) -> list:
        qnorm = sqrt(sum(v * v for v in qw.values())) or 1.0
        out = []
        for w in self._vecs:
            norm = sqrt(sum(v * v for v in w.values())) or 1.0
            dot = sum(v * qw[t] for t, v in w.items() if t in qw)
            out.append(dot / (norm * qnorm))
        return out

    def _rank(self, query: str) -> list:
        if not self.examples:
            return []
        qf = _features(query)
        qw = {t: c * self._idf(t) for t, c in qf.items()}
        s1 = self._scores(qw)
        order1 = sorted(range(len(s1)), key=lambda i: -s1[i])
        # feedback: expand query with top terms of top-3 examples
        fb = {}
        for idx in order1[:3]:
            for t, v in sorted(
                self._vecs[idx].items(), key=lambda kv: -kv[1]
            )[:20]:
                fb[t] = fb.get(t, 0) + v * 0.5
        for t, v in fb.items():
            qw[t] = qw.get(t, 0) + v
        s2 = self._scores(qw)
        return sorted(range(len(s2)), key=lambda i: -s2[i])

    def _section(self, query: str, budget: int) -> str:
        if not self.examples:
            return ""
        parts = []
        total = 0
        for idx in self._rank(query):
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
        budget = max(0, MAX_CHARS - len(input) - 900)
        section = self._section(input, budget)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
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
        return len(self._section("", MAX_CHARS))

    def get_state(self) -> str:
        return dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self._rebuild()
