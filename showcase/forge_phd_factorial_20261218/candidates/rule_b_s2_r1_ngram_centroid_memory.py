"""N-gram Centroid Memory - per-label centroids rank labels; nearest examples shown."""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str) -> Counter:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    return Counter(s[i : i + 3] for i in range(max(1, len(s) - 2)))


class NgramCentroidMemory(MemorySystem):
    """Score labels via char-ngram centroid cosine; show nearest examples of top labels."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._dirty = True
        self._centroids: dict[str, Counter] = {}

    def _rebuild(self) -> None:
        sums: dict[str, Counter] = defaultdict(Counter)
        counts: Counter = Counter()
        for ex in self.examples:
            sums[ex["target"]].update(_ngrams(ex.get("raw_question", ex["input"])))
            counts[ex["target"]] += 1
        self._centroids = {
            lab: Counter({g: v / counts[lab] for g, v in c.items()})
            for lab, c in sums.items()
        }
        self._dirty = False

    def _cos(self, a: Counter, b: Counter) -> float:
        if not a or not b:
            return 0.0
        small, big = (a, b) if len(a) < len(b) else (b, a)
        dot = sum(v * big.get(g, 0.0) for g, v in small.items())
        na = sum(v * v for v in a.values())
        nb = sum(v * v for v in b.values())
        if na <= 0 or nb <= 0:
            return 0.0
        return dot / (na ** 0.5 * nb ** 0.5)

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        if self._dirty:
            self._rebuild()
        q = _ngrams(input)
        label_scores = sorted(
            ((self._cos(q, c), lab) for lab, c in self._centroids.items()),
            key=lambda p: p[0],
            reverse=True,
        )
        # Rank examples: similarity to query, boosted by label centroid score.
        ranked = sorted(
            self.examples,
            key=lambda ex: self._cos(q, _ngrams(ex.get("raw_question", ex["input"])))
            + 0.3 * dict((lab, s) for s, lab in label_scores).get(ex["target"], 0.0),
            reverse=True,
        )
        parts: list[str] = []
        used = 0
        seen_labels: set[str] = set()
        chosen: list[str] = []
        for ex in ranked:
            qq = ex.get("raw_question", ex["input"])
            part = f"Q: {qq}\nA: {ex['target']}"
            if used + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append(part)
            used += len(part) + 2
            seen_labels.add(ex["target"])
        # Backfill remaining budget, missing labels first.
        for ex in ranked:
            if ex["target"] in seen_labels:
                continue
            qq = ex.get("raw_question", ex["input"])
            part = f"Q: {qq}\nA: {ex['target']}"
            if used + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append(part)
            used += len(part) + 2
            seen_labels.add(ex["target"])
        return "\n\n".join(chosen)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(examples_section=self._format(input), input=input)
        response = self.call_llm(prompt[:MAX_CHARS + 2000])
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex: dict[str, Any] = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._dirty = True

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._dirty = True
