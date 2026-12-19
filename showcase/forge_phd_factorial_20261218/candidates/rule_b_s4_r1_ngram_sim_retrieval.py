"""Character n-gram similarity retrieval memory.

Builds character bigram profiles of training examples and the query, scores
overlap via a Dice-like coefficient (robust for arbitrary scripts and dense
tokenization), ranks examples, then backfills the remaining budget with
label-diverse examples.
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
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _bigrams(text: str) -> set[str]:
    t = text.strip()
    if len(t) < 2:
        return {t} if t else set()
    return {t[i : i + 2] for i in range(len(t) - 1)}


class NgramSimRetrieval(MemorySystem):
    """Retrieves examples via character-bigram similarity with coverage backfill."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.profiles: list[set[str]] = []
        self.label_to_indices: dict[str, list[int]] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.profiles.append(_bigrams(ex.get("raw_question", ex["input"])))
            self.label_to_indices.setdefault(ex["target"], []).append(len(self.examples) - 1)

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        qb = _bigrams(input)
        qn = len(qb) or 1
        scored = []
        for i, prof in enumerate(self.profiles):
            inter = len(qb & prof)
            sim = (2.0 * inter) / (qn + len(prof)) if prof else 0.0
            scored.append((sim, i))
        scored.sort(key=lambda p: (-p[0], p[1]))
        parts: list[str] = []
        used_chars = 0
        used: set[int] = set()
        seen_labels: set[str] = set()

        def _try_add(i: int) -> None:
            nonlocal used_chars
            if i in used:
                return
            ex = self.examples[i]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if used_chars + len(part) + 2 > MAX_CHARS:
                used.add(i)  # skip oversized, do not terminate
                return
            parts.append(part)
            used_chars += len(part) + 2
            seen_labels.add(ex["target"])
            used.add(i)

        # Pass 1: top-similarity examples (up to half the budget).
        half = MAX_CHARS // 2
        for _, i in scored:
            if used_chars >= half:
                break
            _try_add(i)
        # Pass 2: ensure every label has at least one representative.
        for label, idxs in self.label_to_indices.items():
            if label in seen_labels:
                continue
            for i in idxs:
                ex = self.examples[i]
                part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
                if used_chars + len(part) + 2 <= MAX_CHARS:
                    _try_add(i)
                    break
        # Pass 3: backfill remaining budget, prioritizing unseen labels.
        for prefer_unseen in (True, False):
            for _, i in scored:
                ex = self.examples[i]
                if prefer_unseen and ex["target"] in seen_labels and len(seen_labels) > 0:
                    continue
                _try_add(i)
                if used_chars >= MAX_CHARS:
                    break
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "profiles": [sorted(p) for p in self.profiles],
                "label_to_indices": self.label_to_indices,
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.profiles = [set(p) for p in data.get("profiles", [])]
        self.label_to_indices = data.get("label_to_indices", {})
