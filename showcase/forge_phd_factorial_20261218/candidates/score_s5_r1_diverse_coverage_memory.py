"""Diverse-Coverage Memory - stratified, coverage-maximizing demonstration sampling.

Learns a deduplicated pool of examples grouped by label. At prediction time,
selects demonstrations greedily to maximize coverage of distinct tokens
while enforcing class balance, yielding a diverse, compact few-shot prompt.
"""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 20000
TARGET_EXAMPLES = 24

PROMPT_TEMPLATE = """Solve the problem below based on the diverse examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class DiverseCoverageMemory(MemorySystem):
    """Coverage-maximizing, class-balanced demonstration selection."""

    def __init__(self, llm: LLMCallable, target: int = TARGET_EXAMPLES) -> None:
        super().__init__(llm)
        self.target = target
        self.class_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.seen_keys: set[str] = set()

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            question = r.get("raw_question", r["input"])
            target = str(r["ground_truth"])
            key = re.sub(r"\s+", " ", question).strip().lower()
            if key in self.seen_keys:
                continue
            self.seen_keys.add(key)
            self.class_examples[target].append(
                {"question": question, "target": target}
            )

    def _select(self, input: str) -> list[dict[str, Any]]:
        classes = sorted(self.class_examples)
        if not classes:
            return []
        q_tokens = _tokens(input)
        per_class = max(1, self.target // len(classes))
        selected: list[dict[str, Any]] = []
        covered: set[str] = set(q_tokens)
        for cls in classes:
            pool = self.class_examples[cls][-per_class * 3 :]
            for _ in range(min(per_class, len(pool))):
                best, best_gain, best_ex = None, -1, None
                for ex in pool:
                    if best is not None and ex is best:
                        continue
                    gain = len(_tokens(ex["question"]) - covered)
                    if gain > best_gain:
                        best_ex, best_gain = ex, gain
                if best_ex is None or best_ex in selected:
                    break
                selected.append(best_ex)
                covered |= _tokens(best_ex["question"])
        return selected

    def _format_examples(self, input: str) -> str:
        parts = []
        total = 0
        for ex in self._select(input):
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_classes": len(self.class_examples),
        }

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps(
            {
                "class_examples": self.class_examples,
                "seen_keys": sorted(self.seen_keys),
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.class_examples = defaultdict(
            list, {k: v for k, v in data.get("class_examples", {}).items()}
        )
        self.seen_keys = set(data.get("seen_keys", []))
