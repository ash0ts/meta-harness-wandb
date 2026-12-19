"""BM25 retrieval memory with nearest-neighbor label voting prior.

Ranks training examples with BM25, retrieves top exemplars, and additionally
computes a weighted vote over target strings from the nearest neighbors.
The prompt injects both the exemplars and the ranked vote as candidate hints,
steering the answer toward the most frequently co-occurring labels.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 10
VOTE_K = 30

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Candidate answers ranked by similarity to similar past cases (most likely first):**
{vote_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Strongly prefer a candidate answer above unless the evidence clearly contradicts it
- Copy the exact formatting of the answers shown

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Bm25LabelVoteMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter = Counter()
        self._avgdl = 1.0
        self._k1 = 1.5
        self._b = 0.75

    def _bm25(self, qtoks: list[str], i: int) -> float:
        ex = self.examples[i]
        dtoks = _tokens(ex.get("raw_question", ex["input"]))
        tf = Counter(dtoks)
        dl = self._doc_lens[i]
        score = 0.0
        for term in qtoks:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log((len(self.examples) - self._df.get(term, 0) + 0.5)
                           / (self._df.get(term, 0) + 0.5) + 1.0)
            score += idf * f * (self._k1 + 1) / (f + self._k1 * (1 - self._b + self._b * dl / self._avgdl))
        return score

    def _ranked(self, input: str) -> list[tuple[float, dict[str, str]]]:
        qtoks = _tokens(input)
        scored = [(self._bm25(qtoks, i), ex)
                  for i, ex in enumerate(self.examples)]
        scored.sort(key=lambda p: p[0], reverse=True)
        return scored

    def _build_sections(self, input: str) -> tuple[str, str, list]:
        ranked = self._ranked(input)
        budget = MAX_CHARS - 4000
        parts: list[str] = []
        total = 0
        top = []
        for score, ex in ranked[: self.top_k if hasattr(self, "top_k") else TOP_K]:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > budget:
                break
            parts.append(part)
            total += len(part) + 2
            top.append((score, ex))
        votes: Counter = Counter()
        for score, ex in ranked[:VOTE_K]:
            votes[ex["target"]] += score + 1e-9
        vote_lines = [f"{i + 1}. {label}" for i, (label, _) in enumerate(votes.most_common(10))]
        return "\n\n".join(parts), "\n".join(vote_lines), top

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section, vote_section, _ = self._build_sections(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            vote_section=vote_section,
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
            dtoks = _tokens(ex.get("raw_question", ex["input"]))
            self._doc_lens.append(max(len(dtoks), 1))
            for term in set(dtoks):
                self._df[term] += 1
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        ex_sec, vote_sec, _ = self._build_sections(self.examples[0]["input"])
        return len(ex_sec) + len(vote_sec)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "doc_lens": self._doc_lens,
                           "df": dict(self._df), "avgdl": self._avgdl})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._doc_lens = data.get("doc_lens", [])
        self._df = Counter(data.get("df", {}))
        self._avgdl = data.get("avgdl", 1.0)
