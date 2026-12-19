"""Label-vote memory: non-LLM nearest-neighbor voting to bias demonstrations.

At predict time, retrieves the nearest stored examples by token-overlap
similarity, tallies a weighted vote over their target labels, and builds the
demonstration set from exemplars of the top-voted labels (plus the nearest
neighbors themselves). Also injects an ordered list of the most plausible
candidate labels as an explicit hint in the prompt. All voting is pure Python.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
DEMO_Q_CAP = 500
K = 15
TOP_LABELS = 4
PER_LABEL = 3

PROMPT = """Solve the problem below based on the examples provided.

{examples}

The most plausible candidate answers for this problem are (best first): {hint}.

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Prefer answers consistent with the candidate list when supported by the problem
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


class EvaltS2R2LabelVoteMemory(MemorySystem):
    """kNN weighted label voting steers which exemplars and hints are shown."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def _vote(self, input: str) -> tuple[list[str], list[dict[str, str]]]:
        """Return (ordered candidate labels, nearest-neighbor exemplars)."""
        q = _tokens(input)
        scored = []
        for i, e in enumerate(self.examples):
            scored.append((_sim(q, _tokens(e.get("raw_question", e["input"]))), -i, e))
        scored.sort(key=lambda t: (-t[0], t[1]))
        neighbors = [e for _, _, e in scored[:K]]
        votes: dict[str, float] = {}
        for e in self.examples:
            s = _sim(q, _tokens(e.get("raw_question", e["input"])))
            votes[e["target"]] = votes.get(e["target"], 0.0) + s
        labels = [l for l, _ in sorted(votes.items(), key=lambda kv: -kv[1])]
        return labels[:TOP_LABELS], neighbors

    def _select(self, input: str) -> list[dict[str, str]]:
        labels, neighbors = self._vote(input)
        chosen: list[dict[str, str]] = []
        seen: set[int] = set()

        def add(e: dict[str, str]) -> None:
            if id(e) not in seen:
                seen.add(id(e))
                chosen.append(e)

        # exemplars of the top-voted labels, nearest-first within each label
        q = _tokens(input)
        for label in labels:
            group = [e for e in self.examples if e["target"] == label]
            group.sort(
                key=lambda e: -_sim(q, _tokens(e.get("raw_question", e["input"])))
            )
            for e in group[:PER_LABEL]:
                add(e)
        for e in neighbors:
            add(e)
        return chosen

    def _format(self, input: str) -> tuple[str, str]:
        labels, _ = self._vote(input)
        hint = ", ".join(labels) if labels else "unknown"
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
        return "\n\n".join(parts), hint

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples, hint = self._format(input)
        prompt = PROMPT.format(examples=examples, hint=hint, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len(self._format("")[0])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
