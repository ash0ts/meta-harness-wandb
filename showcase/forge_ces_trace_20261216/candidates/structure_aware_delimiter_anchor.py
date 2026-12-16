"""Structure-aware delimiter anchoring memory.

Learns the answer-shape statistics of stored targets: how many parts they
have when split on the most frequent internal delimiter, and which
delimiters are used. Retrieves similarity-ranked examples (hybrid Unicode
word + char-bigram TF-IDF) but interleaves them so that examples whose
answer shape matches the most common shapes are always present, and injects
an explicit shape instruction so multi-part answers keep every part and
delimiter intact.
"""

from collections import Counter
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

{shape_line}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Match the answer shape described above exactly, including all parts and delimiters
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


class StructureAwareDelimiterAnchor(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples = []
        self._df = {}
        self._cache = []
        self._delim = ";"
        self._shape_counts = Counter()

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
                w[t] = c * (log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0)
            self._cache.append(sqrt(sum(v * v for v in w.values())) or 1.0)
        # learn delimiter + shape distribution from targets
        cand = Counter()
        for ex in self.examples:
            t = ex["target"]
            for d in [";", "、", "，", ",", "|", " "]:
                if t.count(d) >= 1 and len(d.strip()) > 0:
                    cand[d] += t.count(d)
            if d == " " and " " in t:
                cand[" "] += 0
        self._delim = cand.most_common(1)[0][0] if cand else ";"
        self._shape_counts = Counter(
            len(ex["target"].split(self._delim)) for ex in self.examples
        )

    def _rank(self, query: str) -> list:
        if not self.examples:
            return []
        qf = _features(query)
        n = len(self.examples)
        qw = {}
        for t, c in qf.items():
            qw[t] = c * (log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0)
        qnorm = sqrt(sum(v * v for v in qw.values())) or 1.0
        scores = []
        for i, norm in enumerate(self._cache):
            tf = _features(self.examples[i].get("raw_question", self.examples[i]["input"]))
            dot = sum(
                (c * (log((n + 1) / (self._df.get(t, 0) + 1)) + 1.0)) * qw[t]
                for t, c in tf.items()
                if t in qw
            )
            scores.append(dot / (norm * qnorm))
        return sorted(range(len(self.examples)), key=lambda i: -scores[i])

    def _section(self, query: str, budget: int) -> str:
        if not self.examples:
            return ""
        order = self._rank(query)
        # ensure coverage of top answer shapes even if similarity ranks low
        top_shapes = [s for s, _ in self._shape_counts.most_common(3)]
        seen_shapes = set()
        boosted = []
        for idx in order:
            shape = len(self.examples[idx]["target"].split(self._delim))
            if shape in top_shapes and shape not in seen_shapes:
                boosted.append(idx)
                seen_shapes.add(shape)
        final_order = boosted + [i for i in order if i not in boosted]
        parts = []
        total = 0
        for idx in final_order:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            part = "Q: " + q + "\nA: " + ex["target"]
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            if total >= budget:
                break
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple:
        shapes = ", ".join(
            str(s) + " part(s)" for s, _ in self._shape_counts.most_common(3)
        )
        if self.examples:
            shape_line = (
                "Answer shape: answers in this task usually contain "
                + shapes
                + ", with parts separated by '"
                + self._delim
                + "'. If multiple parts apply, output ALL parts joined by '"
                + self._delim
                + "' exactly as shown in the examples."
            )
        else:
            shape_line = ""
        budget = max(0, MAX_CHARS - len(input) - len(shape_line) - 900)
        section = self._section(input, budget)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=section, shape_line=shape_line, input=input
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
        return len(self._section("", MAX_CHARS))

    def get_state(self) -> str:
        return dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self._rebuild()
