"""Label-profile memory.

Groups stored examples by target label, retrieves the nearest examples to
the query for each candidate label (round-robin across labels), and backfills
the remaining budget with label-diverse examples.
"""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 3

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns and exact answer format shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokset(text: str) -> Counter:
    return Counter(w for w in text.lower().split() if w)


class LabelProfileMemory(MemorySystem):
    """Per-label nearest-neighbor retrieval with round-robin assembly."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._toks: list[Counter] = []
        self._by_label: dict[str, list[int]] = defaultdict(list)

    def _sim(self, q_t: Counter, idx: int) -> float:
        e_t = self._toks[idx]
        inter = sum((q_t & e_t).values())
        union = sum((q_t | e_t).values())
        return inter / union if union else 0.0

    def _build(self, input: str) -> str:
        if not self.examples:
            return ""
        q_t = _tokset(input)

        # Rank within each label, take top few per label.
        picks: list[int] = []
        for label, idxs in self._by_label.items():
            scored = sorted(idxs, key=lambda i: -self._sim(q_t, i))
            picks.extend(scored[:PER_LABEL])
        # Global ranking for remaining examples.
        global_rank = sorted(range(len(self.examples)), key=lambda i: -self._sim(q_t, i))

        # Interleave: per-label picks first, then global order.
        seen: set[int] = set(picks)
        ordered: list[int] = list(picks)
        for i in global_rank:
            if i not in seen:
                ordered.append(i)
                seen.add(i)

        parts: list[str] = []
        total = 0
        used_labels: Counter = Counter()

        def add(idx: int) -> None:
            nonlocal total
            ex = self.examples[idx]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) + 2 <= MAX_CHARS:
                parts.append(part)
                total += len(part) + 2
                used_labels[ex["target"]] += 1

        for idx in ordered:
            add(idx)
        # Backfill pass prioritizing missing labels, skipping oversized.
        for idx in global_rank:
            if self.examples[idx]["target"] not in used_labels:
                add(idx)
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._build(input)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            idx = len(self.examples)
            self.examples.append(ex)
            self._toks.append(_tokset(ex.get("raw_question", ex["input"])))
            self._by_label[ex["target"]].append(idx)

    def get_context_length(self) -> int:
        return len(self._build(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._toks = []
        self._by_label = defaultdict(list)
        for idx, e in enumerate(self.examples):
            self._toks.append(_tokset(e.get("raw_question", e["input"])))
            self._by_label[e["target"]].append(idx)
