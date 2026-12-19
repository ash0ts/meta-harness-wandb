"""Label-stratified diverse exemplar memory.

Groups stored examples by their target label, then picks a diverse medoid-like
subset within each label group (greedy farthest-point on token overlap), so the
in-context demonstration set covers every observed label while remaining compact.
Retrieval orders demos so the most similar exemplars appear last (recency bias).
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
DEMO_Q_CAP = 500
PER_LABEL = 4
SIM_HEAD = 6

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


def _diverse_subset(items: list[dict[str, str]], k: int) -> list[dict[str, str]]:
    """Greedy farthest-point selection over token-overlap similarity."""
    if len(items) <= k:
        return list(items)
    toks = [_tokens(e.get("raw_question", e["input"])) for e in items]
    chosen = [0]
    min_d = [_sim(toks[0], toks[i]) for i in range(len(items))]
    while len(chosen) < k:
        best, best_s = -1, -1.0
        for i in range(len(items)):
            if min_d[i] > best_s:
                best, best_s = i, min_d[i]
        if best < 0 or best_s >= 0.999:
            break
        chosen.append(best)
        for i in range(len(items)):
            d = _sim(toks[best], toks[i])
            if d < min_d[i]:
                min_d[i] = d
    return [items[i] for i in chosen]


class EvaltS2R2StratifiedMedoidMemory(MemorySystem):
    """Per-label diverse exemplar selection with similarity-ordered demos."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def _select(self, input: str) -> list[dict[str, str]]:
        groups: dict[str, list[dict[str, str]]] = {}
        for e in self.examples:
            groups.setdefault(e["target"], []).append(e)
        picked: list[dict[str, str]] = []
        for label in sorted(groups):
            picked.extend(_diverse_subset(groups[label], PER_LABEL))
        q = _tokens(input)
        scored = sorted(
            picked, key=lambda e: _sim(q, _tokens(e.get("raw_question", e["input"])))
        )
        # most similar demos last for recency bias
        return scored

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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
