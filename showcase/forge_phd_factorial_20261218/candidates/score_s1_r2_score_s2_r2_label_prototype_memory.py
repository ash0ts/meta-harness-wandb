"""Label prototype memory with centroid-style keyword profiles.

Learns, per label, the set of tokens most characteristic of that label
(tokens frequent within the label, rare outside it). At predict time it
injects (1) the label vocabulary as constraints and (2) one representative
example per label (the training example with the highest label-specific
token score), plus a few overall best matches by token overlap.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below.

**Known answer categories and their characteristic terms:**
{label_section}

**Examples:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Choose the answer that best matches one of the known categories
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_terms: int = 15,
                 extra_examples: int = 5) -> None:
        super().__init__(llm)
        self.top_terms = top_terms
        self.extra_examples = extra_examples
        self.examples: list[dict[str, str]] = []
        self.label_counts: dict[str, dict[str, int]] = {}
        self.total_by_label: dict[str, int] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            lab = r["ground_truth"]
            self.examples.append({"input": r["input"], "target": lab,
                                  "raw_question": q})
            counts = self.label_counts.setdefault(lab, {})
            for t in set(_tokens(q)):
                counts[t] = counts.get(t, 0) + 1
            self.total_by_label[lab] = self.total_by_label.get(lab, 0) + 1

    def _label_terms(self) -> dict[str, list[str]]:
        out = {}
        for lab, counts in self.label_counts.items():
            n_lab = self.total_by_label[lab]
            n_other = max(1, len(self.examples) - n_lab)
            scored = []
            for tok, c in counts.items():
                c_other = sum(
                    1 for other in self.label_counts.values()
                    if other is not counts and tok in other
                )
                score = (c / n_lab) * (1.0 - c_other / n_other) * (1.0 - c_other / n_other)
                scored.append((score, tok))
            scored.sort(key=lambda x: (-x[0], x[1]))
            out[lab] = [t for _, t in scored[: self.top_terms] if _ > 0]
        return out

    def _representatives(self, label_terms: dict[str, list[str]]) -> list[dict[str, str]]:
        reps = []
        for lab, terms in label_terms.items():
            tset = set(terms)
            best, best_score = None, -1.0
            for ex in self.examples:
                if ex["target"] != lab:
                    continue
                toks = set(_tokens(ex["raw_question"]))
                score = len(toks & tset) / (len(tset) or 1)
                if score > best_score:
                    best, best_score = ex, score
            if best is not None:
                reps.append(best)
        return reps

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(label_section="", examples_section="", input=input)
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {"full_response": response}
        label_terms = self._label_terms()
        label_lines = []
        for lab, terms in sorted(label_terms.items()):
            label_lines.append(f"- {lab}: {', '.join(terms)}")
        label_section = "\n".join(label_lines)
        demos = self._representatives(label_terms)
        qtoks = set(_tokens(input))
        others = sorted(
            self.examples,
            key=lambda e: -len(qtoks & set(_tokens(e["raw_question"]))),
        )[: self.extra_examples]
        for ex in others:
            if ex not in demos:
                demos.append(ex)
        parts, total = [], 0
        for ex in demos:
            part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - len(label_section):
                break
            parts.append(part)
            total += len(part) + 2
        prompt = PROMPT_TEMPLATE.format(
            label_section=label_section,
            examples_section="\n\n".join(parts),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return min(len(self.examples) * 200, MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples,
                           "label_counts": self.label_counts,
                           "total_by_label": self.total_by_label})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.label_counts = data.get("label_counts", {})
        self.total_by_label = data.get("total_by_label", {})
