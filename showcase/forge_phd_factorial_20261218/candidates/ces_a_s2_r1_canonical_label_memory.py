"""Canonical Label Memory.

Learns the exact set of ground-truth labels seen during training and
constrains predictions at test time to be one of those canonical labels.
This fixes label-formatting and label-vocabulary drift (markers, suffixes,
near-synonym label names) while keeping few-shot demonstrations.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Your answer MUST be copied EXACTLY (character-for-character) from one of the allowed answers listed below
- Do not add markers, brackets, tags, suffixes, or any extra characters
- Do not paraphrase or abbreviate the allowed answer

**Allowed answers (choose exactly one, verbatim):**
{label_list}

{{"reasoning": "[your reasoning]", "final_answer": "[your answer exactly as in the allowed list]"}}"""


class CanonicalLabelMemory(MemorySystem):
    """Few-shot memory that constrains output to canonical learned labels."""

    def __init__(self, llm: LLMCallable, max_examples: int = 40) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.labels: list[str] = []
        self.label_counts: dict[str, int] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            target = r["ground_truth"]
            ex = {"input": r["input"], "target": target}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.label_counts[target] = self.label_counts.get(target, 0) + 1
        # Stable ordering: rarest first so rare labels stay visible.
        self.labels = sorted(
            self.label_counts, key=lambda t: (self.label_counts[t], t)
        )

    def _format_examples_section(self) -> str:
        if not self.examples:
            return ""
        to_use = self.examples[-self.max_examples:]
        parts = []
        total = 0
        for ex in to_use:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 4000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_examples_section()
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
            label_list=label_list,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        if answer is None:
            answer = ""
        # Post-hoc canonicalization: strip markers/suffixes, then snap to
        # a known label if the raw answer contains or matches one.
        cleaned = answer.strip()
        for marker in ("[[term]]", "[[", "]]", "<eoa>", "<eos>"):
            cleaned = cleaned.replace(marker, "")
        cleaned = cleaned.strip()
        if cleaned in self.label_counts:
            final = cleaned
        else:
            final = cleaned
            # Snap: prefer the canonical label that appears in the answer.
            hits = [l for l in self.labels if l in cleaned]
            if hits:
                # Longest contained canonical label is the most specific.
                final = max(hits, key=len)
        return final, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "labels": self.labels,
                "label_counts": self.label_counts,
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = data.get("labels", [])
        self.label_counts = data.get("label_counts", {})
