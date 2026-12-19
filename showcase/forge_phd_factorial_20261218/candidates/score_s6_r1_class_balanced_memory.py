"""Class-Balanced Memory - one representative example per class label.

Learns label statistics and stores the shortest example per label, presenting
a balanced, compact demonstration set plus a class-vote hint from the
nearest neighbors. Pure stdlib.
"""

import json
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
BUDGET = 24000

PROMPT_TEMPLATE = """Solve the problem below.

**Examples (one per possible answer):**
{examples_section}

**Known possible answers:**
{labels_section}

**Problem:**
{input}

**Instructions:**
- Your answer should be one of the known possible answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return [t for t in text.lower().split() if any(c.isalnum() for c in t)]


class ClassBalancedMemory(MemorySystem):
    """Compact per-label representative memory with nearest-label hint."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.by_label: dict[str, dict[str, str]] = {}
        self.label_counts: Counter = Counter()
        self.examples: list[dict[str, str]] = []

    def _nearest_label_hint(self, input: str, top_n: int = 3) -> str:
        if not self.examples:
            return ""
        qtokens = set(_tokenize(input))
        scored = []
        for ex in self.examples:
            overlap = len(qtokens & set(_tokenize(ex["input"])))
            scored.append((overlap, ex["target"]))
        scored.sort(key=lambda s: -s[0])
        votes: Counter = Counter()
        for ov, tgt in scored[:top_n]:
            if ov > 0:
                votes[tgt] += 1
        if not votes:
            return ""
        ranked = ", ".join(f"{l} ({c} vote(s))" for l, c in votes.most_common())
        return f"Neighbors suggest: {ranked}"

    def _format_examples(self, budget: int) -> str:
        parts, total = [], 0
        for label in sorted(self.by_label):
            ex = self.by_label[label]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {label}"
            if total + len(part) > budget:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _labels_section(self, budget: int) -> str:
        lines, total = [], 0
        for label, count in self.label_counts.most_common():
            line = f"- {label} (seen {count} times)"
            if total + len(line) > budget:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        hint = self._nearest_label_hint(input)
        examples = self._format_examples(BUDGET - 4000)
        labels = self._labels_section(BUDGET - len(examples))
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples,
            labels_section=labels,
            input=input,
        )
        if hint:
            prompt += f"\n**Hint:** {hint}"
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "hint": hint}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            target = r["ground_truth"]
            self.label_counts[target] += 1
            ex = {"input": r["input"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append({**ex, "target": target})
            cur = self.by_label.get(target)
            key = ex.get("raw_question", ex["input"])
            if cur is None or len(key) < len(cur.get("raw_question", cur["input"])):
                self.by_label[target] = {**ex, "target": target}

    def get_context_length(self) -> int:
        return len(self._format_examples(BUDGET)) + len(self._labels_section(BUDGET))

    def get_state(self) -> str:
        return json.dumps(
            {"by_label": self.by_label, "label_counts": dict(self.label_counts),
             "examples": self.examples},
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.by_label = data.get("by_label", {})
        self.label_counts = Counter(data.get("label_counts", {}))
        self.examples = data.get("examples", [])
