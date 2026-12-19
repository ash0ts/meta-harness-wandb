"""Memory retrieving the nearest example per label (prototypes), plus a
second batch of globally-nearest examples ordered easy-to-hard.

Prototype coverage stabilizes label priors; easy-to-hard ordering gives the
LLM a curriculum from clear cases to ambiguous ones near the query.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_TOKEN_RE = re.compile(r"[a-z0-9']+")

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class PrototypeEasyHardMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, extra_demos: int = 12) -> None:
        super().__init__(llm)
        self.extra_demos = extra_demos
        self.examples: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def _rebuild_idf(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(self._tokens(ex.get("raw_question", ex["input"]))):
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _vec(self, text: str) -> dict[str, float]:
        toks = self._tokens(text)
        counts: dict[str, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        total = sum(counts.values()) or 1
        return {t: (c / total) * self._idf.get(t, 1.0) for t, c in counts.items()}

    def _sim(self, a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        num = sum(a[t] * b.get(t, 0.0) for t in a)
        den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
            sum(v * v for v in b.values()))
        return num / den if den > 0 else 0.0

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            self.examples.append({
                "input": r["input"],
                "target": r["ground_truth"],
                "raw_question": r.get("raw_question", r["input"]),
            })
        self._rebuild_idf()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(examples_section="", input=input)
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {
                "full_response": response, "num_demos": 0}
        qv = self._vec(input)
        sims = [self._sim(qv, self._vec(e.get("raw_question", e["input"])))
                for e in self.examples]
        # nearest prototype per label
        best_per_label: dict[str, tuple[float, dict[str, Any]]] = {}
        for s, ex in zip(sims, self.examples):
            lab = ex["target"]
            if lab not in best_per_label or s > best_per_label[lab][0]:
                best_per_label[lab] = (s, ex)
        prototypes = [v[1] for v in best_per_label.values()]
        # extra nearest neighbors, ordered easy (low sim to prototypes) -> hard
        ranked = sorted(range(len(self.examples)),
                        key=lambda i: -sims[i])[: self.extra_demos]
        seen = set(id(p) for p in prototypes)
        extras = [self.examples[i] for i in ranked
                  if id(self.examples[i]) not in seen]
        # hard = closest to query first? show easiest first: sort ascending sim
        extras = extras[::-1]
        demos = prototypes + extras
        parts, total = [], 0
        for ex in demos:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(parts), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response, "num_demos": len(parts)}

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return sum(len(e.get("raw_question", e["input"])) + len(e["target"]) + 8
                   for e in self.examples[: 6 + self.extra_demos])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_idf()
