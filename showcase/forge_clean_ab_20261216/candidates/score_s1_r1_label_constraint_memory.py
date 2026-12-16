"""Answer-Vocabulary Constraint Memory.

Learns the closed set of answers observed during training and the per-answer
exemplar distribution. At prediction time it (a) enumerates the valid answer
set explicitly in the prompt, (b) shows one representative example for each
answer so the model sees the mapping, and (c) normalizes the model's raw
output back onto the learned vocabulary when it drifts (case, padding,
embedded substrings).
"""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 28000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

{answers_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelConstraintMemory(MemorySystem):
    """Constrain and normalize predictions to the learned answer vocabulary."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list = []
        self.answer_counts: Counter = Counter()

    @staticmethod
    def _text(ex: dict) -> str:
        return ex.get("raw_question", ex["input"])

    def _repr_examples(self) -> list:
        by_answer = defaultdict(list)
        for ex in self.examples:
            key = str(ex["target"])
            by_answer[key].append(ex)
        chosen = []
        for key, exs in by_answer.items():
            chosen.append(min(exs, key=lambda e: len(self._text(e))))
        chosen.sort(key=lambda e: -self.answer_counts[str(e["target"])])
        return chosen

    def _format_examples(self, examples: list) -> str:
        parts = []
        total = 0
        for ex in examples:
            part = "Q: " + self._text(ex) + "\nA: " + str(ex["target"])
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _answers_section(self) -> str:
        if not self.answer_counts:
            return ""
        ordered = [a for a, _ in self.answer_counts.most_common()]
        listing = ", ".join(repr(a) for a in ordered)
        return (
            "**Valid answers (you must choose one of these exactly):**\n"
            + listing
        )

    def _normalize(self, raw: str) -> str:
        if raw is None:
            return ""
        raw = str(raw).strip()
        if not self.answer_counts:
            return raw
        ordered = [a for a, _ in self.answer_counts.most_common()]
        low = raw.lower()
        for a in ordered:
            if raw == a:
                return a
        for a in ordered:
            if low == a.lower():
                return a
        for a in ordered:
            if a and low and (a.lower() in low or low in a.lower()):
                return a
        return raw

    def predict(self, input: str) -> tuple:
        examples = self._repr_examples()
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(examples),
            answers_section=self._answers_section(),
            input=input,
        )
        response = self.call_llm(prompt)
        raw = extract_json_field(response, "final_answer")
        answer = self._normalize(raw)
        return answer, {
            "full_response": response,
            "raw_answer": raw,
            "num_answers": len(self.answer_counts),
        }

    def learn_from_batch(self, batch_results: list) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.answer_counts[str(r["ground_truth"])] += 1

    def get_context_length(self) -> int:
        return len(self._format_examples(self._repr_examples())) + len(
            self._answers_section()
        )

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "answer_counts": dict(self.answer_counts),
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.answer_counts = Counter(data.get("answer_counts", {}))
