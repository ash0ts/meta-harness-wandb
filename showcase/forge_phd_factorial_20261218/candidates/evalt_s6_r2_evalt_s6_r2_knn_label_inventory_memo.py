"""kNN token-overlap retrieval memory with label inventory hint.

Retrieves the top-k most similar stored examples by token Jaccard overlap
and injects them as demonstrations. Additionally lists the full inventory
of distinct answers seen during training so the model considers all
plausible output values.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_DEMOS = 12

PROMPT = """Solve the problem below based on the examples provided.

{examples_section}

**Known possible answers (choose the most fitting one, or answer exactly as shown if appropriate):**
{label_inventory}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Prefer an answer consistent with the known possible answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD = re.compile(r"\w+")


def _tokens(text: str) -> set:
    return set(_WORD.findall(text.lower()))


class KnnLabelInventoryMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_demos: int = MAX_DEMOS) -> None:
        super().__init__(llm)
        self.max_demos = max_demos
        self.examples: list[dict[str, str]] = []

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        scored = []
        for ex in self.examples:
            t = _tokens(ex.get("raw_question", ex["input"]))
            if q or t:
                score = len(q & t) / (len(q | t) + 1e-9)
            else:
                score = 0.0
            scored.append((score, ex))
        scored.sort(key=lambda p: -p[0])
        return [ex for _, ex in scored[: self.max_demos]]

    def _format(self, demos: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in demos:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS // 2:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._retrieve(input)
        labels = []
        seen = set()
        for ex in self.examples:
            lab = ex["target"]
            if lab not in seen:
                seen.add(lab)
                labels.append(lab)
        inv = "; ".join(labels)
        if len(inv) > 4000:
            inv = inv[:4000]
        prompt = PROMPT.format(
            examples_section=self._format(demos),
            label_inventory=inv or "(none)",
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(demos)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._format(self._retrieve("")))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
