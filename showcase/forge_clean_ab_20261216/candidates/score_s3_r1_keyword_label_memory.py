"""Keyword-label association memory.

Learns which keywords (distinctive words) co-occur with which labels, then
presents generic demonstrations plus a ranked list of the most
label-indicative keywords for the query to guide the model.
"""

import hashlib
import json
import math
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 25000
DEMO_CHARS = 15000
N_DEMOS = 8

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

{keyword_note}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return {w.strip(".,!?;:()'\"").lower() for w in text.split() if len(w) > 2}


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class KeywordLabelMemory(MemorySystem):
    """Learn keyword-to-label associations and surface them at predict time."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.assoc: dict[str, dict[str, int]] = {}

    def _update_assoc(self, text: str, label: str) -> None:
        for t in _tokens(text):
            self.assoc.setdefault(t, {}).setdefault(label, 0)
            self.assoc[t][label] += 1

    def _keyword_note(self, input: str) -> str:
        if not self.assoc:
            return ""
        q = _tokens(input)
        scores: dict[str, float] = {}
        for t in q:
            counts = self.assoc.get(t)
            if not counts:
                continue
            total = sum(counts.values())
            for label, c in counts.items():
                pmi = math.log((c / total) / 0.5 + 1e-9)
                scores[label] = scores.get(label, 0.0) + c / total * pmi
        if not scores:
            return ""
        ranked = sorted(scores.items(), key=lambda p: -p[1])[:5]
        hints = "; ".join(f"{lbl} (score {s:.2f})" for lbl, s in ranked)
        return (
            "**Statistical hints from training data — words in this problem "
            f"historically associate with these answers:** {hints}"
        )

    def _format_examples(self, seed: int) -> str:
        if not self.examples:
            return ""
        rng = random.Random(seed)
        pool = list(self.examples[-N_DEMOS:])
        rng.shuffle(pool)
        parts = []
        total = 0
        for ex in pool:
            part = f"Q: {ex['raw_question']}\nA: {ex['target']}"
            if total + len(part) > DEMO_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(seed),
            keyword_note=self._keyword_note(input),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            label = str(r["ground_truth"])
            self.examples.append({"raw_question": q, "target": label})
            self._update_assoc(q, label)

    def get_context_length(self) -> int:
        return len(self._format_examples(0)) + len(self._keyword_note(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "assoc": self.assoc})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.assoc = data.get("assoc", {})
