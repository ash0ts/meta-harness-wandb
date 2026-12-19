"""Class-prototype memory.

Groups stored examples by ground-truth label and, at predict time, presents
one representative example per label plus a note of label frequencies,
forcing balanced coverage of every class in the demonstrations.
"""

import hashlib
import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 12000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

{label_note}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class ClassPrototypeMemory(MemorySystem):
    """Balance demonstrations across all observed labels."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _by_label(self) -> dict[str, list[dict[str, str]]]:
        groups: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            groups.setdefault(ex["target"], []).append(ex)
        return groups

    def _format_examples(self, seed: int) -> tuple[str, str]:
        groups = self._by_label()
        if not groups:
            return "", ""
        rng = random.Random(seed)
        parts = []
        total = 0
        for label in sorted(groups):
            pool = groups[label][-1:]
            rng.shuffle(pool)
            for ex in pool:
                part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
                if total + len(part) > MAX_CHARS:
                    break
                parts.append(part)
                total += len(part) + 2
        counts = {str(lbl): len(v) for lbl, v in groups.items()}
        note = "**Known answer categories and their frequencies:** " + json.dumps(
            dict(sorted(counts.items()))
        )
        return "\n\n".join(parts), note

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        examples_section, label_note = self._format_examples(seed)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            label_note=label_note,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            self.examples.append({
                "raw_question": r.get("raw_question", r["input"]),
                "target": str(r["ground_truth"]),
            })

    def get_context_length(self) -> int:
        ex, note = self._format_examples(0)
        return len(ex) + len(note)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
