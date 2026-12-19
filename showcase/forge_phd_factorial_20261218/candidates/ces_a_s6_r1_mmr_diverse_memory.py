"""MMR Diverse Memory - maximal-marginal-relevance exemplar selection.

Builds a token-frequency index during learning (stdlib only). At predict
time, greedily selects exemplars that are both relevant to the query and
mutually diverse, avoiding redundant demonstrations within the budget.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 20
LAMBDA = 0.6

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower()))


class MmrDiverseMemory(MemorySystem):
    """Select diverse, relevant exemplars via maximal marginal relevance."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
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

    def _idf(self) -> dict[str, float]:
        n = len(self.examples)
        return {t: math.log((n + 1) / (df + 1)) + 1.0
                for t, df in self.doc_freq.items()}

    def _cos(self, a: dict[str, int], b: dict[str, int],
             idf: dict[str, float]) -> float:
        va = {t: c * idf.get(t, 1.0) for t, c in a.items()}
        vb = {t: c * idf.get(t, 1.0) for t, c in b.items()}
        na = math.sqrt(sum(v * v for v in va.values())) or 1.0
        nb = math.sqrt(sum(v * v for v in vb.values())) or 1.0
        dot = sum(va[t] * vb.get(t, 0.0) for t in va)
        return dot / (na * nb)

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        idf = self._idf()
        q = self._index(input)
        rel = [self._cos(q, d, idf) for d in self.tf]
        cand = sorted(range(len(self.examples)), key=lambda i: -rel[i])[:200]
        picked: list[int] = []
        while cand and len(picked) < TOP_K:
            best, best_score = None, -1e9
            for i in cand:
                red = max((self._cos(self.tf[i], self.tf[j], idf)
                           for j in picked), default=0.0)
                score = LAMBDA * rel[i] - (1 - LAMBDA) * red
                if score > best_score:
                    best, best_score = i, score
            picked.append(best)
            cand.remove(best)
        parts, total, out = [], 0, []
        for i in picked:
            ex = self.examples[i]
            qtext = ex.get("raw_question", ex["input"])
            part = f"Q: {qtext}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
            out.append(ex)
        return out

    def _format(self, picked: list[dict[str, str]]) -> str:
        return "\n\n".join(
            f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            for e in picked)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        picked = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(picked), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(picked)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("sample query")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples, self.doc_freq, self.tf = [], {}, []
        self.learn_from_batch(
            [{"input": e["input"], "ground_truth": e["target"],
              **({"raw_question": e["raw_question"]}
                 if "raw_question" in e else {})}
             for e in data.get("examples", [])])
