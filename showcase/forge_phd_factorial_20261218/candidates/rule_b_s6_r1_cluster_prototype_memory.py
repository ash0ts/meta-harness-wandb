"""Cluster-prototype retrieval memory.

Mechanism: for each ground-truth label, greedily cluster its training
examples into fine-grained prototypes (near-duplicate groups by
character n-gram Jaccard). At predict time, rank prototypes by lexical
overlap with the query, then backfill the budget with representative
examples from top prototypes and one example per unrepresented label.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Match the problem to the closest example patterns above
- Answer in exactly the same format as the example answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]", text.lower()):
        counts[t] = counts.get(t, 0) + 1
    return counts


class ClusterPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 500):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.prototypes: list[list[dict[str, str]]] = []

    def _text(self, ex: dict[str, str]) -> str:
        return ex.get("raw_question", ex["input"])

    def _rebuild(self) -> None:
        # Greedy near-duplicate clustering per label.
        groups: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            groups.setdefault(ex["target"], []).append(ex)
        self.prototypes = []
        for label, exs in groups.items():
            reps: list[dict[str, str]] = []
            for ex in exs:
                tk = _tokens(self._text(ex))
                merged = False
                for rep in reps:
                    rk = _tokens(self._text(rep))
                    inter = sum((tk.get(t, 0) and rk.get(t, 0)) for t in tk)
                    norm = math.sqrt(sum(v * v for v in tk.values())) * \
                        math.sqrt(sum(v * v for v in rk.values())) or 1.0
                    if inter / norm > 0.8:
                        merged = True
                        break
                if not merged:
                    reps.append(ex)
            self.prototypes.append(reps)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild()

    def _part(self, ex: dict[str, str]) -> str:
        return f"Q: {self._text(ex)}\nA: {ex['target']}"

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        qnorm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for idx, reps in enumerate(self.prototypes):
            best = (0.0, reps[0])
            for rep in reps:
                rk = _tokens(self._text(rep))
                dot = sum(v * rk.get(t, 0) for t, v in q.items())
                rn = math.sqrt(sum(v * v for v in rk.values())) or 1.0
                s = dot / (qnorm * rn)
                if s > best[0]:
                    best = (s, rep)
            scored.append((best[0], idx, best[1]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen: list[dict[str, str]] = []
        used = 0
        for _, _, rep in scored:
            cost = len(self._part(rep)) + 2
            if used + cost > MAX_CHARS:
                continue
            chosen.append(rep)
            used += cost
        # Backfill with diverse members of top prototypes.
        seen_labels = {e["target"] for e in chosen}
        for _, idx, _ in scored:
            for ex in self.prototypes[idx]:
                if ex in chosen:
                    continue
                cost = len(self._part(ex)) + 2
                if used + cost > MAX_CHARS:
                    continue
                chosen.append(ex)
                used += cost
                seen_labels.add(ex["target"])
                if len(chosen) >= self.max_examples:
                    return chosen
        return chosen

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(self._part(e) for e in chosen),
            input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(chosen)}

    def get_context_length(self) -> int:
        return sum(len(self._part(e)) + 2 for e in self.examples[-50:])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._rebuild()
