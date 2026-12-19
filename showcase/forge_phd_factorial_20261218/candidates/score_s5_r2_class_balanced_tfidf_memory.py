"""Memory retrieving demos via TF-IDF similarity with per-class quotas.

Ensures every known label is represented in context, which helps on
multi-class tasks where pure similarity retrieval can bias toward
majority labels.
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


class ClassBalancedTfidfMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, total_demos: int = 20) -> None:
        super().__init__(llm)
        self.total_demos = total_demos
        self.examples: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}
        self._df: dict[str, int] = {}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def _rebuild_idf(self) -> None:
        self._df = {}
        for ex in self.examples:
            for t in set(self._tokens(ex.get("raw_question", ex["input"]))):
                self._df[t] = self._df.get(t, 0) + 1
        n = max(1, len(self.examples))
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in self._df.items()}

    def _vec(self, text: str) -> dict[str, float]:
        toks = self._tokens(text)
        if not toks:
            return {}
        counts: dict[str, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        total = sum(counts.values())
        return {t: (c / total) * self._idf.get(t, 1.0) for t, c in counts.items()}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            self.examples.append({
                "input": r["input"],
                "target": r["ground_truth"],
                "raw_question": r.get("raw_question", r["input"]),
            })
        self._rebuild_idf()

    def _select_demos(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qv = self._vec(input)
        scored = []
        for i, ex in enumerate(self.examples):
            ev = self._vec(ex.get("raw_question", ex["input"]))
            if ev and qv:
                num = sum(qv[t] * ev.get(t, 0.0) for t in qv)
                den = math.sqrt(sum(v * v for v in qv.values())) * math.sqrt(
                    sum(v * v for v in ev.values()))
                sim = num / den if den > 0 else 0.0
            else:
                sim = 0.0
            scored.append((sim, i))
        scored.sort(reverse=True)
        by_label: dict[str, list[int]] = {}
        for _, i in scored:
            by_label.setdefault(self.examples[i]["target"], []).append(i)
        k = len(by_label)
        per_class = max(1, self.total_demos // max(1, k))
        chosen: list[int] = []
        for idxs in by_label.values():
            chosen.extend(idxs[:per_class])
        chosen.sort()
        return [self.examples[i] for i in chosen]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        demos = self._select_demos(input)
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
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_demos": len(parts)}

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return sum(len(e.get("raw_question", e["input"])) + len(e["target"]) + 8
                   for e in self.examples[: self.total_demos])

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_idf()
