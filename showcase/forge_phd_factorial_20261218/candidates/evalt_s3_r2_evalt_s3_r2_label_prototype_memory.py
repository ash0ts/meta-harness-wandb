"""Label prototype memory.

Learns per-label representative exemplars: keeps the shortest (most generic)
and the longest (most specific?) no — keeps the shortest plus highest
distinctive-token examples per label. Demonstrations are grouped by label so
the model sees the full label vocabulary. Domain-agnostic.
"""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = 4) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, str]] = []
        self._label_freq: Counter = Counter()
        self._label_docs: dict[str, list[dict[str, str]]] = defaultdict(list)

    def _select(self) -> list[dict[str, str]]:
        """Pick per-label prototypes: shortest, longest, and most distinctive."""
        chosen: list[dict[str, str]] = []
        for label, docs in self._label_docs.items():
            pool = list(docs)
            scored = []
            for i, ex in enumerate(pool):
                q = ex.get("raw_question", ex["input"])
                # distinctive = rare tokens shared with few other labels
                toks = set(_tokens(q))
                rarity = sum(
                    1.0 / max(1, len(self._label_tokens.get(t, {label})))
                    for t in toks
                )
                scored.append((rarity, len(q), -i, ex))
            scored.sort(key=lambda x: (-x[0], x[1]))
            # mix: top-distinctive plus shortest
            picks = [s[3] for s in scored[: self.per_label - 1]]
            shortest = min(pool, key=lambda ex: len(ex.get("raw_question", ex["input"])))
            if all(id(p) != id(shortest) for p in picks):
                picks.append(shortest)
            chosen.extend(picks[: self.per_label])
        return chosen

    def _format(self, chosen: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in chosen:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        chosen = self._select()
        prompt = PROMPT.format(examples_section=self._format(chosen), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(chosen),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._label_docs[ex["target"]].append(ex)
        self._rebuild_label_tokens()

    def _rebuild_label_tokens(self) -> None:
        self._label_tokens = defaultdict(set)
        for label, docs in self._label_docs.items():
            for ex in docs:
                for t in set(_tokens(ex.get("raw_question", ex["input"]))):
                    self._label_tokens[t].add(label)

    def get_context_length(self) -> int:
        return len(self._format(self._select()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._label_docs = defaultdict(list)
        for ex in self.examples:
            self._label_docs[ex["target"]].append(ex)
        self._rebuild_label_tokens()
