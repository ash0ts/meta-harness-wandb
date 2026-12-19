"""Mutual-information keyword retrieval memory.

Ranks vocabulary terms by pointwise mutual information with each label,
retrieves training examples sharing the highest-PMI terms with the query,
then backfills remaining character budget prioritizing unseen labels.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 24

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class MiKeywordRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.toks: list[set[str]] = []
        self.pmi: dict[str, dict[str, float]] = {}
        self.n_docs = 0

    def _recompute(self) -> None:
        self.n_docs = len(self.examples)
        self.pmi = {}
        if self.n_docs == 0:
            return
        label_docs: dict[str, list[set[str]]] = {}
        for ex, tk in zip(self.examples, self.toks):
            label_docs.setdefault(ex["target"], []).append(tk)
        for label, docs in label_docs.items():
            p_label = len(docs) / self.n_docs
            tf: dict[str, int] = {}
            for tk in docs:
                for w in tk:
                    tf[w] = tf.get(w, 0) + 1
            for w, c in tf.items():
                p_wl = c / self.n_docs
                pmi = math.log(p_wl / (0.5 * p_label))
                self.pmi.setdefault(w, {})[label] = pmi

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.toks.append(_tokens(ex.get("raw_question", ex["input"])))
        self._recompute()

    def _score(self, i: int, q: set[str]) -> float:
        overlap = q & self.toks[i]
        total = 0.0
        for w in overlap:
            vals = self.pmi.get(w)
            if vals:
                total += max(vals.values())
        return total

    def _build_prompt(self, input: str) -> str:
        overhead = len(
            PROMPT_TEMPLATE.format(examples_section="", input=input)
        ) + 200
        budget = max(0, MAX_CHARS - overhead)
        q = _tokens(input)
        scored = sorted(
            ((i, self._score(i, q)) for i in range(len(self.examples))),
            key=lambda p: (-p[1], p[0]),
        )
        ranked_ids = [i for i, _ in scored[:TOP_K]]
        seen_labels = {self.examples[i]["target"] for i in ranked_ids}
        parts: list[str] = []
        chosen: set[int] = set(ranked_ids)

        def add(i: int) -> None:
            nonlocal budget
            ex = self.examples[i]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if len(part) > budget:
                return
            parts.append(part)
            budget -= len(part) + 2
            chosen.add(i)

        for i in ranked_ids:
            add(i)
        missing = [i for i, e in enumerate(self.examples)
                   if e["target"] not in seen_labels]
        rest = [i for i, e in enumerate(self.examples)
                if e["target"] in seen_labels]
        for i in missing + rest:
            if budget <= 0:
                break
            if i not in chosen:
                add(i)
        return PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(parts), input=input
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._build_prompt(input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._build_prompt(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.toks = [_tokens(e.get("raw_question", e["input"]))
                     for e in self.examples]
        self._recompute()