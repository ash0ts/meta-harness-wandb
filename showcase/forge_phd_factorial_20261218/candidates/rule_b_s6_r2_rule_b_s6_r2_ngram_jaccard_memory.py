"""N-gram Jaccard memory.

Ranks stored examples by character n-gram Jaccard similarity to the query,
then backfills remaining character budget with label-diverse examples.
"""

import json
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
NGRAM_SIZE = 2

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns and answer format shown in the examples above exactly
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> set:
    text = "".join(text.split())
    if len(text) < NGRAM_SIZE:
        return {text} if text else set()
    return {text[i:i + NGRAM_SIZE] for i in range(len(text) - NGRAM_SIZE + 1)}


class NgramJaccardMemory(MemorySystem):
    """Retrieve nearest examples via character n-gram Jaccard similarity."""

    def __init__(self, llm: LLMCallable, top_k: int = 40) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self._grams: list[set] = []

    def _build_examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        q_grams = _ngrams(input)
        scored = []
        for idx, ex in enumerate(self.examples):
            grams = self._grams[idx]
            if q_grams and grams:
                inter = len(q_grams & grams)
                union = len(q_grams | grams)
                sim = inter / union if union else 0.0
            else:
                sim = 0.0
            scored.append((sim, idx))
        ranked = [idx for _, idx in sorted(scored, key=lambda p: (-p[0], p[1]))]

        parts: list[str] = []
        total = 0
        used_labels: Counter = Counter()

        def fits(part: str) -> bool:
            return total + len(part) + 2 <= MAX_CHARS

        # Top-ranked examples first.
        for idx in ranked[: self.top_k]:
            ex = self.examples[idx]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if fits(part):
                parts.append(part)
                total += len(part) + 2
                used_labels[ex["target"]] += 1

        # Backfill: prioritize labels not yet represented, skip oversized.
        remaining = [i for i in ranked[self.top_k:]]
        unseen = [i for i in remaining if self.examples[i]["target"] not in used_labels]
        rest = [i for i in remaining if i not in set(unseen)]
        for idx in unseen + rest:
            ex = self.examples[idx]
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if fits(part):
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._build_examples_section(input)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._grams.append(_ngrams(ex.get("raw_question", ex["input"])))

    def get_context_length(self) -> int:
        return len(self._build_examples_section(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._grams = [_ngrams(e.get("raw_question", e["input"])) for e in self.examples]
