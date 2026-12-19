"""Class-Balanced Prototype Memory - builds one prototype example per distinct
label plus a compact label-usage summary, maximizing label coverage within the
character budget.

Also cleans near-duplicate training examples so the budget goes to coverage of
distinct patterns rather than repeats.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """First, here is the complete list of possible answers observed in similar cases:
{label_list}

Now solve the problem below based on the worked examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Match the style of the examples exactly when writing your answer
- If a case fits several answers, list them joined the same way the examples do
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _near_duplicate(a: str, b: str) -> bool:
    """Cheap character-bigram Jaccard check for near-duplicate questions."""
    def grams(s: str) -> set[str]:
        s = s.strip().lower()
        return {s[i : i + 2] for i in range(len(s) - 1)}
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return False
    return len(ga & gb) / len(ga | gb) > 0.8


class BalancedPrototypeMemory(MemorySystem):
    """One high-coverage prototype per label, deduplicated, plus label list."""

    def __init__(self, llm: LLMCallable, per_label: int = 2) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []

    def _select_examples(self) -> list[dict[str, str]]:
        """Pick up to per_label examples per label, skipping near-duplicates."""
        by_label: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            by_label.setdefault(ex["target"], []).append(ex)
        chosen: list[dict[str, str]] = []
        for label, exs in by_label.items():
            picked: list[dict[str, str]] = []
            for ex in exs:
                q = ex.get("raw_question", ex["input"])
                if any(_near_duplicate(q, p.get("raw_question", p["input"])) for p in picked):
                    continue
                picked.append(ex)
                if len(picked) >= self.per_label:
                    break
            chosen.extend(picked)
        return chosen

    def _format_examples_section(self) -> str:
        chosen = self._select_examples()
        parts: list[str] = []
        total = 0
        for ex in chosen:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS // 2:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _format_label_list(self) -> str:
        labels: list[str] = []
        seen: set[str] = set()
        for ex in self.examples:
            if ex["target"] not in seen:
                seen.add(ex["target"])
                labels.append(ex["target"])
        lines: list[str] = []
        total = 0
        for lab in labels:
            line = f"- {lab}"
            if total + len(line) + 1 > MAX_CHARS // 3:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines) if lines else "(none yet)"

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            label_list=self._format_label_list(),
            examples_section=self._format_examples_section(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._format_examples_section()) + len(self._format_label_list())

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
