"""Compact surrogate memory with deduplication and compression.

Instead of storing every example, it deduplicates near-identical inputs
(exact-normalized) and stores a compressed surrogate: a short input digest
plus the answer. At prediction time it builds demonstrations from the
surrogates, keeping total context well under the char cap, and orders
them by recency.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_DEMOS = 40
TRUNCATE = 200


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _compress(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    return text[:TRUNCATE] + ("..." if len(text) > TRUNCATE else "")


class CompactSurrogateMemory(MemorySystem):
    """Deduplicated, compressed demonstrations ordered by recency."""

    def __init__(self, llm: LLMCallable, max_demos: int = MAX_DEMOS):
        super().__init__(llm)
        self.max_demos = max_demos
        self.store: list[dict[str, str]] = []
        self.seen: dict[str, int] = {}

    def _format_examples(self) -> str:
        if not self.store:
            return ""
        parts, total = [], 0
        for ex in reversed(self.store[-self.max_demos :]):  # most recent first
            part = f"Q: {ex['short']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_stored": len(self.store),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            key = _normalize(r.get("raw_question", r["input"]))
            target = r["ground_truth"]
            if key in self.seen:
                idx = self.seen[key]
                self.store[idx]["target"] = target
                continue
            self.seen[key] = len(self.store)
            self.store.append(
                {
                    "short": _compress(r.get("raw_question", r["input"])),
                    "target": target,
                }
            )

    def get_context_length(self) -> int:
        return len(self._format_examples())

    def get_state(self) -> str:
        return json.dumps({"store": self.store, "seen": self.seen}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.store = data.get("store", [])
        self.seen = data.get("seen", {})
