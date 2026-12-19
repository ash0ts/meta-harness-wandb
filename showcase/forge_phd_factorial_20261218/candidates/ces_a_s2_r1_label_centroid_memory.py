"""Label Centroid Memory.

For each distinct ground-truth label, keeps a small set of representative
training examples (longest, most informative) and presents a balanced
demonstration set: one or more examples per label. Also injects the full
list of known labels with prior counts, guiding the model toward the
exact label vocabulary.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
DEMO_BUDGET = 21000
PER_LABEL = 2

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Known possible answers (with counts from training data):**
{label_info}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Your final answer must be one of the known possible answers, copied exactly
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelCentroidMemory(MemorySystem):
    """Balanced per-label representative demonstrations."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.by_label: dict[str, list[dict[str, str]]] = {}
        self.label_counts: dict[str, int] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            target = r["ground_truth"]
            q = r.get("raw_question", r["input"])
            self.label_counts[target] = self.label_counts.get(target, 0) + 1
            self.by_label.setdefault(target, []).append({"q": q, "target": target})

    def _label_info(self) -> str:
        lines = []
        for lab in sorted(self.label_counts, key=lambda t: (-self.label_counts[t], t)):
            lines.append(f"- {lab} ({self.label_counts[lab]} training examples)")
        return "\n".join(lines)

    def _format_examples_section(self) -> str:
        parts = []
        total = 0
        for lab in sorted(self.by_label):
            pool = sorted(self.by_label[lab], key=lambda e: -len(e["q"]))
            for ex in pool[:PER_LABEL]:
                part = f"Q: {ex['q']}\nA: {ex['target']}"
                if total + len(part) > DEMO_BUDGET:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples_section(),
            label_info=self._label_info(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        if answer is None:
            return "", {"full_response": response}
        cleaned = answer.strip()
        for marker in ("[[term]]", "[[", "]]", "<eoa>", "<eos>"):
            cleaned = cleaned.replace(marker, "")
        cleaned = cleaned.strip()
        if cleaned not in self.label_counts:
            hits = [l for l in self.by_label if l in cleaned]
            if hits:
                cleaned = max(hits, key=len)
        return cleaned, {"full_response": response}

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps(
            {"by_label": self.by_label, "label_counts": self.label_counts}
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.by_label = data.get("by_label", {})
        self.label_counts = data.get("label_counts", {})
