"""Cluster-Prototype Memory.

Groups stored examples into k character-n-gram centroid clusters and injects
the nearest cluster prototype members as demonstrations. Keeps the label
vocabulary and per-label exemplars in state so the solver can reuse them.
"""

import hashlib
import json
import math
import random
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_CLUSTERS = 12
MAX_DEMOS = 40

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+|[^\w\s]", re.UNICODE)


def _stable_seed(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _vec(text: str) -> dict[str, float]:
    """Sparse character-3gram term-frequency vector."""
    t = text.lower()
    grams = [t[i:i + 3] for i in range(max(1, len(t) - 2))]
    vec: dict[str, float] = {}
    for g in grams:
        vec[g] = vec.get(g, 0.0) + 1.0
    return vec


def _cos(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(b) < len(a):
        a, b = b, a
    dot = 0.0
    for k, v in a.items():
        w = b.get(k)
        if w:
            dot += v * w
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class ClusterPrototypeMemory(MemorySystem):
    """Cluster stored examples, inject nearest cluster prototypes."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.centroids: dict[str, dict[str, float]] = {}
        self.assign: list[int] = []

    # ---------- learning (no LLM calls) ----------
    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_clusters()

    def _rebuild_clusters(self) -> None:
        n = len(self.examples)
        if n == 0:
            self.centroids = {}
            self.assign = []
            return
        k = max(1, min(MAX_CLUSTERS, int(math.isqrt(n))))
        rng = random.Random(1234)
        idx = list(range(n))
        if n > k:
            rng.shuffle(idx)
        centroids = [_vec(self._text(self.examples[i])) for i in idx[:k]]
        assign = [0] * n
        for _ in range(10):
            moved = False
            for i, ex in enumerate(self.examples):
                v = _vec(self._text(ex))
                best_j, best_s = 0, -2.0
                for j, c in enumerate(centroids):
                    s = _cos(v, c)
                    if s > best_s:
                        best_s, best_j = s, j
                if assign[i] != best_j:
                    assign[i] = best_j
                    moved = True
            new_cent: list[dict[str, float]] = []
            for j in range(k):
                members = [i for i in range(n) if assign[i] == j]
                acc: dict[str, float] = {}
                for i in members:
                    for g, w in _vec(self._text(self.examples[i])).items():
                        acc[g] = acc.get(g, 0.0) + w
                m = float(len(members))
                if m > 0:
                    new_cent.append({g: w / m for g, w in acc.items()})
                else:
                    new_cent.append(centroids[j])
            centroids = new_cent
            if not moved:
                break
        self.centroids = {str(j): centroids[j] for j in range(len(centroids))}
        self.assign = assign

    def _text(self, ex: dict[str, Any]) -> str:
        return str(ex.get("raw_question", ex["input"]))

    # ---------- selection ----------
    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qv = _vec(input)
        if self.centroids:
            best_j, best_s = "0", -2.0
            for j, c in self.centroids.items():
                s = _cos(qv, c)
                if s > best_s:
                    best_s, best_j = s, j
            members = [self.examples[i] for i in range(len(self.examples))
                       if self.assign[i] == int(best_j)]
        else:
            members = list(self.examples)
        rng = random.Random(_stable_seed(input))
        if len(members) > MAX_DEMOS:
            members = rng.sample(members, MAX_DEMOS)
        # Rank members by similarity to the query for the most relevant demos.
        members.sort(key=lambda ex: -_cos(qv, _vec(self._text(ex))))
        return members[:MAX_DEMOS]

    def _format(self, demos: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        total = 0
        for ex in demos:
            part = f"Q: {self._text(ex)}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    # ---------- inference ----------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select(input)
        section = self._format(demos)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "centroids": self.centroids,
                           "assign": self.assign}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.centroids = data.get("centroids", {})
        self.assign = data.get("assign", [])
