"""Word-overlap retrieval memory with neighbor label-consensus hints.

Retrieves the nearest training examples by token Jaccard overlap, injects
them as demonstrations, and additionally states the most common labels
among the nearest neighbors as a hint. Backfills unused character budget
with examples of labels not yet represented.
"""

import json
import re
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class ConsensusHintMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 50, k_neighbors: int = 7):
        super().__init__(llm)
        self.max_examples = max_examples
        self.k_neighbors = k_neighbors
        self.examples: list[dict[str, str]] = []
        self._toks: list[set[str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"], "raw_question": q}
            self.examples.append(ex)
            self._toks.append(_tokens(q))

    def _rank(self, query: str) -> list[int]:
        if not self.examples:
            return []
        qt = _tokens(query)
        scores = []
        for i, toks in enumerate(self._toks):
            inter = len(qt & toks)
            union = len(qt | toks)
            scores.append((inter / union if union else 0.0, i))
        scores.sort(key=lambda p: (-p[0], p[1]))
        return [i for _, i in scores]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        ranked = self._rank(input)
        if not ranked:
            prompt = (
                "Solve the problem below.\n\n"
                f"**Problem:**\n{input}\n\n"
                '- Respond in JSON format\n\n'
                '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
            )
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": 0}

        # consensus hint from nearest neighbors
        votes: dict[str, int] = {}
        for i in ranked[: self.k_neighbors]:
            lab = self.examples[i]["target"]
            votes[lab] = votes.get(lab, 0) + 1
        top_labels = [l for l, _ in sorted(votes.items(), key=lambda p: (-p[1], p[0]))[:3]]

        # select demos: nearest first, then backfill unrepresented labels
        chosen_ids: list[int] = []
        chosen_set: set[int] = set()
        labels: set[str] = set()
        for i in ranked:
            if len(chosen_ids) >= self.max_examples:
                break
            chosen_ids.append(i)
            chosen_set.add(i)
            labels.add(self.examples[i]["target"])

        parts: list[str] = []
        total = 0
        hint = (
            "The most frequent answers among the closest examples are: "
            + ", ".join(top_labels)
            + ".\n\n"
        )
        budget = MAX_CHARS - len(hint)
        for i in chosen_ids:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            budget -= len(part) + 2
            labels.add(ex["target"])
        # backfill with unrepresented-label examples
        for i, ex in enumerate(self.examples):
            if i in chosen_set or ex["target"] in labels:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if len(part) + 2 > budget:
                continue
            parts.append(part)
            budget -= len(part) + 2
            labels.add(ex["target"])

        section = hint + "\n\n".join(parts)
        prompt = (
            "Solve the problem below based on the examples provided.\n\n"
            f"{section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n- Follow the patterns shown in the examples above\n"
            "- Consider the hint about frequent answers\n"
            "- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def get_context_length(self) -> int:
        return min(len(self.examples) * 200, MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._toks = [_tokens(ex.get("raw_question", ex["input"])) for ex in self.examples]
