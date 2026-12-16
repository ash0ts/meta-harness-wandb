"""Character n-gram retrieval memory with per-label prototype exemplars.

Groups training examples by target string, selects a compact representative
subset per label, and retrieves per-query via character 3-gram Jaccard
similarity (robust for structured strings and cross-script text). Injects
one exemplar per label plus nearest neighbors, emphasizing exact formatting.
"""

import json
import re
from collections import defaultdict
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
- Copy the answer format of the examples exactly, including every delimiter and marker
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())
    if len(t) < 3:
        return {t}
    return {t[i:i + 3] for i in range(len(t) - 2)}


class NgramLabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.by_label: dict[str, list[int]] = defaultdict(list)

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        return inter / (len(a) + len(b) - inter)

    def _rep_indices(self, label: str) -> list[int]:
        """Pick up to 2 diverse representatives: first and most dissimilar."""
        idxs = self.by_label.get(label, [])
        if not idxs:
            return []
        if len(idxs) == 1:
            return idxs
        first = idxs[0]
        first_g = _ngrams(self.examples[first].get("raw_question", self.examples[first]["input"]))
        best, best_d = idxs[1], -1.0
        for j in idxs[1:]:
            g = _ngrams(self.examples[j].get("raw_question", self.examples[j]["input"]))
            d = 1.0 - self._jaccard(first_g, g)
            if d > best_d:
                best, best_d = j, d
        return [first, best]

    def _build_examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        qg = _ngrams(input)
        # One representative exemplar per label (format anchors).
        chosen: list[int] = []
        seen_labels: set[str] = set()
        for label in self.by_label:
            reps = self._rep_indices(label)
            chosen.extend(reps[:1])
            seen_labels.add(label)
        # Then nearest neighbors by n-gram similarity.
        scored = []
        for i, ex in enumerate(self.examples):
            g = _ngrams(ex.get("raw_question", ex["input"]))
            scored.append((self._jaccard(qg, g), i))
        scored.sort(key=lambda p: p[0], reverse=True)
        budget = MAX_CHARS - 4000
        parts: list[str] = []
        total = 0
        used: set[int] = set()
        for i in chosen:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            used.add(i)
        for score, i in scored:
            if i in used or score <= 0.0:
                continue
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > budget:
                break
            parts.append(part)
            total += len(part) + 2
            used.add(i)
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._build_examples_section(input),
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
            self.by_label[ex["target"]].append(len(self.examples) - 1)

    def get_context_length(self) -> int:
        sample = self.examples[0]["input"] if self.examples else ""
        return len(self._build_examples_section(sample))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples,
                           "by_label": {k: v for k, v in self.by_label.items()}})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.by_label = defaultdict(list, data.get("by_label", {}))
