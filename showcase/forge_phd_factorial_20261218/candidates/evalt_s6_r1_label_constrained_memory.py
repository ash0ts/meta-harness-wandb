"""Label-Constrained Memory - learns the set of valid target labels from training
data and forces the model to compose its answer from those exact labels.

Helps with near-miss formatting errors: the model must pick from the observed
label inventory (including exact multi-label strings seen in training) rather
than inventing close-but-wrong label variants.
"""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Your final_answer MUST be copied exactly from the list of valid answers below (choose one, or join several exactly as they appear, matching the style of the examples):
{label_list}
- Do not add, remove, or reformat any label text. Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelConstrainedMemory(MemorySystem):
    """Few-shot memory augmented with an explicit inventory of valid labels."""

    def __init__(self, llm: LLMCallable, max_examples: int = 30) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.label_counts: dict[str, int] = {}

    def _format_examples_section(self) -> str:
        if not self.examples:
            return ""
        # Prefer examples whose labels are rare, to expose the model to all labels.
        by_label: dict[str, dict[str, str]] = {}
        rest: list[dict[str, str]] = []
        for ex in self.examples:
            tgt = ex["target"]
            if tgt not in by_label:
                by_label[tgt] = ex
            else:
                rest.append(ex)
        chosen = list(by_label.values()) + rest
        parts: list[str] = []
        total = 0
        for ex in chosen:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS // 2:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _format_label_list(self) -> str:
        # Sort by frequency (most common first), cap by characters.
        labels = sorted(self.label_counts, key=lambda k: -self.label_counts[k])
        lines: list[str] = []
        total = 0
        for lab in labels:
            line = f"- {lab}"
            if total + len(line) + 1 > MAX_CHARS // 2:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_examples_section()
        label_list = self._format_label_list() if self.label_counts else "(no labels seen yet; answer freely)"
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
            label_list=label_list,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        # Post-hoc snapping: if answer closely matches a known label, snap to it.
        if self.label_counts and answer:
            best = None
            best_score = 0.0
            for lab in self.label_counts:
                a, b = set(answer), set(lab)
                if not a or not b:
                    continue
                inter = len(a & b)
                score = inter / max(len(a), len(b))
                if score > best_score:
                    best_score = score
                    best = lab
            if best is not None and best_score >= 0.9 and answer != best:
                answer = best
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.label_counts[r["ground_truth"]] = self.label_counts.get(r["ground_truth"], 0) + 1

    def get_context_length(self) -> int:
        return len(self._format_examples_section()) + len(self._format_label_list())

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "label_counts": self.label_counts}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.label_counts = data.get("label_counts", {})
