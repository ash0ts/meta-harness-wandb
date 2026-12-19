"""Label-balanced informative-example MemorySystem.

Selects demonstrations per label using a mutual-information style token score
(chi-square-like token-label association), picking the most label-indicative
examples for each class so the LLM sees strong label-to-cue mappings.
Stdlib only; zero LLM calls during learning.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LabelInformativeMemory(MemorySystem):
    """Per-label demonstrations ranked by token-label informativeness."""

    def __init__(self, llm: LLMCallable, per_label: int = 10) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, Any]] = []
        self._tok_scores: dict[str, float] = {}
        self._dirty = True

    def _build_scores(self) -> None:
        n = len(self.examples)
        if n == 0:
            self._tok_scores = {}
            self._dirty = False
            return
        tok_lab: dict[str, Counter] = defaultdict(Counter)
        lab_count: Counter = Counter()
        for ex in self.examples:
            lab_count[ex["target"]] += 1
            for t in set(ex["tokens"]):
                tok_lab[t][ex["target"]] += 1
        scores: dict[str, float] = {}
        for t, labs in tok_lab.items():
            tot = sum(labs.values())
            # KL divergence of token label distribution vs prior
            kl = 0.0
            for lab, c in labs.items():
                p = c / tot
                q = lab_count[lab] / n
                if q > 0:
                    kl += p * math.log(p / q)
            scores[t] = kl * math.log(1 + tot)
        self._tok_scores = scores
        self._dirty = False

    def _example_score(self, ex: dict[str, Any]) -> float:
        s = 0.0
        toks = set(ex["tokens"])
        if not toks:
            return 0.0
        for t in toks:
            s += self._tok_scores.get(t, 0.0)
        return s / max(len(toks), 1)

    def _selected(self) -> list[dict[str, Any]]:
        if self._dirty:
            self._build_scores()
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in self.examples:
            by_label[ex["target"]].append(ex)
        chosen: list[dict[str, Any]] = []
        for lab, pool in by_label.items():
            pool.sort(key=lambda e: -self._example_score(e))
            chosen.extend(pool[: self.per_label])
        return chosen

    def _format(self, selected: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._format(self._selected()) if self.examples else ""
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            ex["tokens"] = _tokens(ex.get("raw_question", ex["input"]))
            self.examples.append(ex)
        self._dirty = True

    def get_context_length(self) -> int:
        return len(self._format(self._selected()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "per_label": self.per_label})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.per_label = data.get("per_label", self.per_label)
        self.examples = data.get("examples", [])
        self._dirty = True
