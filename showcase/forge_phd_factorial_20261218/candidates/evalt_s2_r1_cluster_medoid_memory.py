"""Cluster-Medoid Diversity Memory.

Clusters stored training examples with k-means over bag-of-words vectors and
uses each cluster's medoid (most central example) as a diverse demonstration.
Covers the training distribution broadly while keeping context compact.
No LLM calls during learning.
"""

import json
import math
import re
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


class ClusterMedoidMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, k: int = 12, iters: int = 8) -> None:
        super().__init__(llm)
        self.k = k
        self.iters = iters
        self.examples: list[dict[str, str]] = []
        self._medoids: list[dict[str, str]] = []

    def _rebuild(self) -> None:
        if not self.examples:
            self._medoids = []
            return
        vecs = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        n = len(vecs)
        k = min(self.k, n)
        # deterministic seeding: spread indices evenly
        centroids = [vecs[(i * n) // k] for i in range(k)]
        assign = [0] * n
        for _ in range(self.iters):
            for i, v in enumerate(vecs):
                best, bestd = 0, -1.0
                for c, cv in enumerate(centroids):
                    if not cv and not v:
                        d = 1.0
                    else:
                        inter = len(v & cv)
                        union = len(v) + len(cv) - inter
                        d = inter / union if union else 0.0
                    if d > bestd:
                        best, bestd = c, d
                assign[i] = best
            new_cent: list[set[str]] = []
            for c in range(k):
                members = [vecs[i] for i in range(n) if assign[i] == c]
                if not members:
                    new_cent.append(set())
                    continue
                total: set[str] = set()
                for m in members:
                    total |= m
                new_cent.append(total)
            if new_cent == centroids:
                break
            centroids = new_cent
        # pick medoid per cluster: member with max average similarity
        medoids: list[dict[str, str]] = []
        for c in range(k):
            members = [i for i in range(n) if assign[i] == c]
            if not members:
                continue
            best_i, best_s = members[0], -1.0
            for i in members:
                s = 0.0
                for j in members:
                    u = len(vecs[i]) + len(vecs[j]) - len(vecs[i] & vecs[j])
                    s += (len(vecs[i] & vecs[j]) / u) if u else 1.0
                s /= len(members)
                if s > best_s:
                    best_i, best_s = i, s
            medoids.append(self.examples[best_i])
        self._medoids = medoids

    def _format(self) -> str:
        parts, total = [], 0
        for ex in self._medoids:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format()
        prompt = (
            "Solve the problem below based on the diverse examples provided.\n\n"
            f"{examples_section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n- The examples cover distinct regions of the data\n"
            "- Pick the answer category that best fits the problem\n"
            "- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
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
        self._rebuild()

    def get_context_length(self) -> int:
        return len(self._format())

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "k": self.k,
                "iters": self.iters,
                "medoids": self._medoids,
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.k = data.get("k", self.k)
        self.iters = data.get("iters", self.iters)
        self._medoids = data.get("medoids", [])
        if self.examples and not self._medoids:
            self._rebuild()
