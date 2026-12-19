"""Answer Prototype Memory.

Learns the answer space (observed labels and their frequencies) plus a small
set of compact prototype examples for each answer. At inference the prompt
groups demonstrations under each possible answer and explicitly constrains
final_answer to the observed answer set, targeting label-space confusion on
fine-grained classification tasks. Cold-start safe: with no learned state the
examples section is simply empty.
"""

import hashlib
import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_Q_CHARS = 200
PER_ANSWER = 8

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- The answer must be exactly one of the possible answers shown above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class AnswerPrototypeMemory(MemorySystem):
    """Per-answer prototype demonstrations plus explicit answer-space constraint."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.prototypes: dict[str, list[str]] = {}
        self.counts: dict[str, int] = {}
        self.seen: set[str] = set()

    @staticmethod
    def _short(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text if len(text) <= MAX_Q_CHARS else text[:MAX_Q_CHARS] + "..."

    def _per_answer(self, n_answers: int) -> int:
        """Adaptively shrink demos per answer so every answer fits the budget."""
        if n_answers == 0:
            return PER_ANSWER
        budget_per_answer = MAX_CHARS // n_answers
        return max(1, min(PER_ANSWER, budget_per_answer // (MAX_Q_CHARS + 20)))

    def _format_examples_section(self) -> str:
        if not self.prototypes:
            return ""
        answers = sorted(self.prototypes, key=lambda a: (-self.counts.get(a, 0), a))
        per = self._per_answer(len(answers))
        units: list[str] = []
        for answer in answers:
            units.append(f"Possible answer: {answer}")
            for question in self.prototypes[answer][:per]:
                units.append(f"Q: {question}\nA: {answer}")
        parts: list[str] = []
        total = 0
        for unit in units:
            sep = 1 if parts else 0
            if total + sep + len(unit) > MAX_CHARS:
                break
            parts.append(unit)
            total += sep + len(unit)
        return "\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples_section(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_answers": len(self.prototypes),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            raw = r.get("raw_question", r["input"])
            question = self._short(raw)
            target = str(r["ground_truth"])
            key = hashlib.sha256(
                (question.lower() + "\x00" + target.lower()).encode()
            ).hexdigest()
            if key in self.seen:
                continue
            self.seen.add(key)
            self.counts[target] = self.counts.get(target, 0) + 1
            bucket = self.prototypes.setdefault(target, [])
            bucket.append(question)
            if len(bucket) > PER_ANSWER:
                # Keep the shortest prototypes: most token-efficient demos
                bucket.sort(key=len)
                del bucket[PER_ANSWER:]

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps(
            {
                "prototypes": self.prototypes,
                "counts": self.counts,
                "seen": sorted(self.seen),
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.prototypes = data.get("prototypes", {})
        self.counts = data.get("counts", {})
        self.seen = set(data.get("seen", []))
