"""Hybrid memory: global diverse medoid exemplars + per-query nearest-neighbor augmentation.

Maintains a compact, diverse core set of exemplars (greedy farthest-point /
medoid style selection over token-overlap similarity) plus per-query retrieval
of the most similar stored examples. Demo questions are truncated so long
inputs stay inside the global character budget.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
DEMO_Q_CAP = 600
CORE_SIZE = 24
KNN_K = 12

PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


class EvaltS2R2MedoidKnnHybrid(MemorySystem):
    """Diverse core exemplars plus similarity-based per-query retrieval."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.core: list[dict[str, str]] = []

    # ---- learning (no LLM calls) ----
    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_core()

    def _rebuild_core(self) -> None:
        """Greedy farthest-point selection for a diverse, compact core set."""
        if not self.examples:
            self.core = []
            return
        toks = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        n = len(self.examples)
        core_idx = [0]
        min_dist = [_sim(toks[0], toks[i]) for i in range(n)]
        while len(core_idx) < min(CORE_SIZE, n):
            best, best_score = -1, -1.0
            for i in range(n):
                if min_dist[i] > best_score:
                    best, best_score = i, min_dist[i]
            if best < 0 or best_score >= 0.999:
                break
            core_idx.append(best)
            for i in range(n):
                d = _sim(toks[best], toks[i])
                if d < min_dist[i]:
                    min_dist[i] = d
        self.core = [self.examples[i] for i in core_idx]

    # ---- retrieval ----
    def _select(self, input: str) -> list[dict[str, str]]:
        q_toks = _tokens(input)
        scored = [
            (_sim(q_toks, _tokens(e.get("raw_question", e["input"]))), -i, e)
            for i, e in enumerate(self.examples)
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        knn = [e for _, _, e in scored[:KNN_K] if e not in self.core]
        seen: set[int] = set()
        chosen: list[dict[str, str]] = []
        for e in self.core + knn:
            if id(e) in seen:
                continue
            seen.add(id(e))
            chosen.append(e)
        return chosen

    def _format(self, input: str) -> str:
        parts, total = [], 0
        for e in self._select(input):
            q = e.get("raw_question", e["input"])
            if len(q) > DEMO_Q_CAP:
                q = q[:DEMO_Q_CAP]
            part = f"Q: {q}\nA: {e['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    # ---- prediction (1 LLM call) ----
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "core": self.core})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.core = data.get("core", [])
