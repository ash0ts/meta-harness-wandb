"""Compressed Balanced Memory.

Learns a demonstration bank of (question, answer) pairs during training, then
serves a deduplicated, answer-balanced, compressed demonstration set:
- questions are whitespace-collapsed and length-truncated so many more
  distinct demonstrations fit inside the fixed character budget,
- duplicate (question, answer) pairs are dropped,
- examples are interleaved round-robin across answers so every observed
  answer appears early and frequently in the context.
"""

import hashlib
import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_Q_CHARS = 400

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class CompressBalancedMemory(MemorySystem):
    """Deduplicated, answer-balanced, compressed few-shot demonstration bank."""

    def __init__(self, llm: LLMCallable, max_examples: int = 9999) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.seen: set[str] = set()

    @staticmethod
    def _compress(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > MAX_Q_CHARS:
            text = text[:MAX_Q_CHARS] + "..."
        return text

    def _balanced_pairs(self) -> list[tuple[str, str]]:
        """Interleave examples round-robin across answers."""
        buckets: dict[str, list[str]] = {}
        for ex in self.examples:
            buckets.setdefault(ex["target"], []).append(ex["question"])
        ordered: list[tuple[str, str]] = []
        keys = sorted(buckets)
        depth = 0
        while True:
            added = False
            for key in keys:
                if depth < len(buckets[key]):
                    ordered.append((buckets[key][depth], key))
                    added = True
            if not added:
                return ordered
            depth += 1

    def _format_examples_section(self) -> str:
        if not self.examples:
            return ""
        parts: list[str] = []
        total = 0
        for question, target in self._balanced_pairs():
            part = f"Q: {question}\nA: {target}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples_section(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            raw = r.get("raw_question", r["input"])
            question = self._compress(raw)
            target = str(r["ground_truth"])
            key = hashlib.sha256(
                (question.lower() + "\x00" + target.lower()).encode()
            ).hexdigest()
            if key in self.seen:
                continue
            self.seen.add(key)
            self.examples.append({"question": question, "target": target})
        if len(self.examples) > self.max_examples:
            self.examples = self.examples[-self.max_examples :]

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "seen": sorted(self.seen)}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.seen = set(data.get("seen", []))
