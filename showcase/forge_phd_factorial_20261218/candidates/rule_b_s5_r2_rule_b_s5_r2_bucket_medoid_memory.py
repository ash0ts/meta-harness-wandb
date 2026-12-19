"""Hash-bucket clustering memory with medoid representatives.

Clusters training examples via MinHash-style character shingle signatures,
stores one representative (medoid) per cluster, retrieves clusters most
similar to the query, and backfills remaining budget with examples of
labels not yet represented.
"""

import json
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
K = 16  # signature size
SHINGLE = 4


def _hash(x: str) -> int:
    h = 5381
    for ch in x:
        h = ((h * 33) ^ ord(ch)) & 0xFFFFFFFF
    return h


def _shingles(text: str) -> set[str]:
    t = " " + text + " "
    return {t[i:i + SHINGLE] for i in range(max(1, len(t) - SHINGLE + 1))}


def _signature(shingles: set[str]) -> tuple[int, ...]:
    sig = []
    for k in range(K):
        m = min(((_hash(s + str(k)) * 31 + k) & 0xFFFFFFFF) for s in shingles) if shingles else 0
        sig.append(m)
    return tuple(sig)


class BucketMedoidMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 60):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self._sig: list[tuple[int, ...]] = []
        self._sh: list[set[str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"input": r["input"], "target": r["ground_truth"], "raw_question": q}
            self.examples.append(ex)
            s = _shingles(q)
            self._sh.append(s)
            self._sig.append(_signature(s))

    def _cluster(self) -> dict[tuple[int, ...], list[int]]:
        buckets: dict[tuple[int, ...], list[int]] = {}
        for i, sig in enumerate(self._sig):
            buckets.setdefault(sig, []).append(i)
        return buckets

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qsh = _shingles(query)
        qsig = _signature(qsh)
        buckets = self._cluster()
        # rank buckets by signature agreement with query
        ranked_buckets = sorted(
            buckets.values(),
            key=lambda b: (-sum(1 for a, c in zip(self._sig[b[0]], qsig) if a == c), self._sig[b[0]]),
        )
        chosen: list[dict[str, str]] = []
        chosen_ids: set[int] = set()
        labels: set[str] = set()
        for bucket in ranked_buckets:
            for i in bucket:
                chosen.append(self.examples[i])
                chosen_ids.add(i)
                labels.add(self.examples[i]["target"])
                if len(chosen) >= self.max_examples:
                    break
            if len(chosen) >= self.max_examples:
                break
        # backfill with unrepresented labels
        budget = MAX_CHARS - sum(len(c.get("raw_question", c["input"])) + len(c["target"]) + 8 for c in chosen)
        for i, ex in enumerate(self.examples):
            if i in chosen_ids:
                continue
            if ex["target"] in labels and budget < 2000:
                continue
            cost = len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 8
            if cost > budget:
                continue
            chosen.append(ex)
            chosen_ids.add(i)
            labels.add(ex["target"])
            budget -= cost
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
            "- Respond in JSON format\n\n"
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
        self._sh, self._sig = [], []
        for ex in self.examples:
            s = _shingles(ex.get("raw_question", ex["input"]))
            self._sh.append(s)
            self._sig.append(_signature(s))
