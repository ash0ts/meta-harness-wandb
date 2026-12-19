"""Label-Medoid Coverage Memory.

For each distinct target label, keeps the most central training example
(medoid) plus its nearest neighbors, and injects a balanced set of
demonstrations covering every known label so the solver sees the full
answer space, not just locally similar cases.
"""

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 3
MAX_DEMOS = 45

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


class LabelMedoidMemory(MemorySystem):
    """Balanced per-label medoid demonstrations covering the label space."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.medoids: dict[str, int] = {}

    def _text(self, ex: dict[str, Any]) -> str:
        return str(ex.get("raw_question", ex["input"]))

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._recompute_medoids()

    def _recompute_medoids(self) -> None:
        by_label: dict[str, list[int]] = {}
        for i, ex in enumerate(self.examples):
            by_label.setdefault(ex["target"], []).append(i)
        toks = [_tokens(self._text(ex)) for ex in self.examples]
        medoids: dict[str, int] = {}
        for label, idxs in by_label.items():
            if len(idxs) <= 1:
                medoids[label] = idxs[0]
                continue
            sample = idxs if len(idxs) <= 25 else sorted(idxs, key=_stable_seed)[:25]
            best_i, best_s = sample[0], -1.0
            for i in sample:
                s = sum(_sim(toks[i], toks[j]) for j in sample if j != i)
                if s > best_s:
                    best_i, best_s = i, s
            medoids[label] = best_i
        self.medoids = medoids

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(input)
        by_label: dict[str, list[int]] = {}
        for i, ex in enumerate(self.examples):
            by_label.setdefault(ex["target"], []).append(i)
        demos: list[dict[str, Any]] = []
        # Every label contributes its medoid first, then nearest neighbors.
        for label in sorted(self.medoids, key=lambda l: -len(by_label[l])):
            idxs = by_label[label]
            m = self.medoids[label]
            rest = sorted((i for i in idxs if i != m),
                          key=lambda i: (-_sim(q, _tokens(self._text(self.examples[i]))),
                                         _stable_seed(self._text(self.examples[i]))))
            chosen = [m] + rest[:PER_LABEL - 1]
            demos.extend(self.examples[i] for i in chosen)
            if len(demos) >= MAX_DEMOS:
                break
        return demos[:MAX_DEMOS]

    def _format(self, demos: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        total = 0
        for ex in demos:
            part = f"Q: {self._text(ex)}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select(input)
        section = self._format(demos)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "medoids": self.medoids},
                          ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.medoids = data.get("medoids", {})
