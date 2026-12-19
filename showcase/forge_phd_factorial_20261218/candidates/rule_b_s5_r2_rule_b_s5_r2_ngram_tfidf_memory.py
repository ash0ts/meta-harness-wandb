"""Character n-gram TF-IDF similarity memory.

Ranks training examples by TF-IDF cosine similarity to the query using
character n-grams, then label-balances the selected demonstrations and
backfills any remaining character budget with examples of unrepresented
labels.
"""

import json
import math
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
NGRAM = 3


def _ngrams(text: str) -> list[str]:
    t = " " + text + " "
    return [t[i:i + NGRAM] for i in range(max(1, len(t) - NGRAM + 1))]


class NgramTfidfMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 60):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self._df: dict[str, int] = {}
        self._docs: list[dict[str, int]] = []

    def _index(self, text: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for g in _ngrams(text):
            counts[g] = counts.get(g, 0) + 1
        return counts

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"], "raw_question": q}
            self.examples.append(ex)
            tf = self._index(q)
            self._docs.append(tf)
            for g in tf:
                self._df[g] = self._df.get(g, 0) + 1

    def _idf(self, g: str) -> float:
        return math.log((1 + len(self._docs)) / (1 + self._df.get(g, 0))) + 1.0

    def _rank(self, query: str) -> list[int]:
        if not self.examples:
            return []
        qtf = self._index(query)
        qvec = {g: c * self._idf(g) for g, c in qtf.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self._docs):
            dot = sum(c * self._idf(g) * qvec.get(g, 0.0) for g, c in tf.items())
            dnorm = math.sqrt(sum((c * self._idf(g)) ** 2 for g, c in tf.items())) or 1.0
            scores.append((dot / (qnorm * dnorm), i))
        scores.sort(key=lambda p: (-p[0], p[1]))
        return [i for _, i in scores]

    def _select(self, query: str) -> list[dict[str, str]]:
        ranked = self._rank(query)
        seen_labels: dict[str, int] = {}
        chosen: list[dict[str, str]] = []
        for i in ranked:
            lab = self.examples[i]["target"]
            if seen_labels.get(lab, 0) >= 4 and len(chosen) < len(ranked):
                continue
            seen_labels[lab] = seen_labels.get(lab, 0) + 1
            chosen.append(self.examples[i])
            if len(chosen) >= self.max_examples:
                break
        # backfill remaining budget with unrepresented labels
        chosen_set = {id(c) for c in chosen}
        labels_in = set(seen_labels)
        budget = MAX_CHARS - sum(len(c.get("raw_question", c["input"])) + len(c["target"]) + 8 for c in chosen)
        for ex in self.examples:
            if id(ex) in chosen_set:
                continue
            cost = len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 8
            if cost > budget:
                continue
            chosen.append(ex)
            chosen_set.add(id(ex))
            budget -= cost
            if ex["target"] not in labels_in:
                labels_in.add(ex["target"])
        return chosen

    def _format(self, examples: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in examples:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._format(self._select(input))
        prompt = (
            "Solve the problem below based on the examples provided.\n\n"
            f"{section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n- Follow the patterns shown in the examples above\n"
            '- Respond in JSON format\n\n'
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def get_context_length(self) -> int:
        return len(self._format(self.examples))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._df, self._docs = {}, []
        for ex in self.examples:
            tf = self._index(ex.get("raw_question", ex["input"]))
            self._docs.append(tf)
            for g in tf:
                self._df[g] = self._df.get(g, 0) + 1
