"""Character n-gram cluster centroid memory.

Builds character n-gram profiles for stored examples, clusters them greedily
around high-coverage centroids, and at predict time retrieves representatives
from the clusters most similar to the query plus one stratum from every
other cluster for coverage. Stdlib only.
"""

import json
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
BUDGET = 25000
N = 4
MAX_CLUSTERS = 24
PER_CLUSTER = 2

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _profile(text: str) -> Counter:
    t = text.lower()
    return Counter(t[i : i + N] for i in range(max(len(t) - N + 1, 0)))


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    return inter / (sum(a.values()) * sum(b.values())) ** 0.5


class NgramClusterMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.profiles: list[Counter] = []
        self.assignments: list[int] = []
        self.centroids: list[Counter] = []

    def _rebuild(self) -> None:
        self.centroids, self.assignments = [], []
        for i, prof in enumerate(self.profiles):
            best, best_s = -1, -1.0
            for c, cent in enumerate(self.centroids):
                s = _cos(prof, cent)
                if s > best_s:
                    best, best_s = c, s
            if best >= 0 and best_s >= 0.28:
                self.assignments.append(best)
                self.centroids[best].update(prof)
            elif len(self.centroids) < MAX_CLUSTERS:
                self.centroids.append(Counter(prof))
                self.assignments.append(len(self.centroids) - 1)
            else:
                self.assignments.append(best)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self.profiles.append(_profile(ex.get("raw_question", ex["input"])))
        self._rebuild()

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qp = _profile(query)
        sims = [_cos(qp, c) for c in self.centroids]
        order = sorted(range(len(self.centroids)), key=lambda c: -sims[c])
        by_cluster: dict[int, list[int]] = {}
        for i, a in enumerate(self.assignments):
            by_cluster.setdefault(a, []).append(i)
        chosen: list[int] = []
        for c in order:
            members = by_cluster.get(c, [])
            members.sort(key=lambda i: -_cos(qp, self.profiles[i]))
            take = PER_CLUSTER if c == order[0] else 1
            chosen.extend(members[:take])
        return [self.examples[i] for i in chosen]

    def _format(self, demos: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in demos:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > BUDGET:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select(input)
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(demos), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def get_context_length(self) -> int:
        return len(self._format(self._select("sample query")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.profiles = [_profile(ex.get("raw_question", ex["input"])) for ex in self.examples]
        self._rebuild()
