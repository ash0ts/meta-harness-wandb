"""BM25-style lexical retrieval memory.

Indexes stored examples with term-frequency statistics (idf weighting) and
retrieves the most lexically relevant demonstrations for each query, instead
of injecting all examples. Pure stdlib; no LLM calls in learning.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_DEMOS = 30

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOP = set("the a an of to in for is are on and or with by from at as it this that be was".split())


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


class Bm25LexicalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, k: float = 1.5, b: float = 0.75) -> None:
        super().__init__(llm)
        self.k = k
        self.b = b
        self.examples: list[dict[str, str]] = []
        self.doc_tfs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.df: Counter = Counter()

    def _index(self, ex: dict[str, str]) -> None:
        toks = _tokenize(ex.get("raw_question", ex["input"]))
        tf = Counter(toks)
        self.examples.append(ex)
        self.doc_tfs.append(tf)
        self.doc_lens.append(len(toks))
        for term in tf:
            self.df[term] += 1

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self._index(ex)

    def _idf(self, term: str) -> float:
        n = len(self.examples)
        return math.log((n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5) + 1.0)

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q_toks = _tokenize(query)
        avg_len = sum(self.doc_lens) / len(self.doc_lens) or 1.0
        scores = []
        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i] or 1
            s = 0.0
            for t in q_toks:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * f * (self.k + 1) / (f + self.k * (1 - self.b + self.b * dl / avg_len))
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        chosen = [self.examples[i] for _, i in scores[:MAX_DEMOS]]
        return chosen

    def _format(self, demos: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in demos:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(demos), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self.examples[-MAX_DEMOS:]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples, self.doc_tfs, self.doc_lens = [], [], []
        self.df = Counter()
        for ex in data.get("examples", []):
            self._index(ex)
