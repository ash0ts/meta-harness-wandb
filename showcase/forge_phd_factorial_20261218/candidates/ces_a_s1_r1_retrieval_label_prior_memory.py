"""Retrieval Memory with Label-Prior Constraints.

Stores all examples, retrieves the most similar ones per query via lexical
overlap, and injects the observed label vocabulary with frequency priors so
the solver answers using known labels when applicable.
"""

import hashlib
import json
import math
import re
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
- If the problem matches one of the known answers above, reuse that exact answer
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _stable_seed(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / math.sqrt(len(a) * len(b))


class RetrievalLabelPriorMemory(MemorySystem):
    """Retrieve similar examples and bias answers toward known labels."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.label_counts: dict[str, int] = {}

    def _text(self, ex: dict[str, Any]) -> str:
        return str(ex.get("raw_question", ex["input"]))

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.label_counts[r["ground_truth"]] = (
                self.label_counts.get(r["ground_truth"], 0) + 1)

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(input)
        scored = []
        for ex in self.examples:
            s = _overlap(q, _tokens(self._text(ex)))
            scored.append((s, _stable_seed(self._text(ex)), ex))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [ex for _, _, ex in scored[:MAX_DEMOS]]

    def _prior_section(self) -> str:
        if not self.label_counts:
            return ""
        items = sorted(self.label_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lines = [f"- {lab} (seen {n} times)" for lab, n in items[:40]]
        return "Known answers observed so far:\n" + "\n".join(lines)

    def _format(self, demos: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        total = 0
        prior = self._prior_section()
        if prior:
            parts.append(prior)
            total += len(prior) + 2
        for ex in demos:
            part = f"Q: {self._text(ex)}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._retrieve(input)
        section = self._format(demos)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        # Snap near-miss answers to an exact known label when possible.
        if answer:
            best, best_score = None, 0.0
            at = _tokens(answer)
            for lab in self.label_counts:
                s = _overlap(at, _tokens(lab))
                if s > best_score:
                    best, best_score = lab, s
            if best is not None and best_score >= 0.8:
                answer = best
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self._retrieve("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples,
                           "label_counts": self.label_counts},
                          ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.label_counts = data.get("label_counts", {})
