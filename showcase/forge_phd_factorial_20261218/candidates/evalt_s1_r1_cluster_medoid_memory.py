"""Cluster-Medoid Few-Shot Memory: per label, keep the most central
(medoid-like) examples by token-overlap similarity; include label priors."""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

BUDGET = 22000
KEEP = 6

PROMPT = """Solve the problem below based on the examples provided.

**Observed answers and frequencies:** {stats}

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Prefer answers that appear in the observed answers
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tok(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class ClusterMedoidMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, keep: int = KEEP) -> None:
        super().__init__(llm)
        self.keep = keep
        self.by_label: dict[str, list] = defaultdict(list)
        self.label_counts: Counter = Counter()

    def _medoids(self, label: str) -> list:
        exs = self.by_label[label]
        if len(exs) <= self.keep:
            return list(exs)
        toks = [_tok(e.get("raw_question", e["input"])) for e in exs]
        scores = []
        for i in range(len(exs)):
            s = 0
            for j in range(len(exs)):
                if i == j or not toks[j]:
                    continue
                s += len(toks[i] & toks[j]) / (len(toks[j]) + 1)
            scores.append((s, i))
        scores.sort(reverse=True)
        picked = sorted(i for _, i in scores[: self.keep])
        return [exs[i] for i in picked]

    def _format(self) -> str:
        parts, total = [], 0
        for label in sorted(self.by_label):
            for ex in self._medoids(label):
                q = ex.get("raw_question", ex["input"])
                part = "Q: %s\nA: %s" % (q, ex["target"])
                if total + len(part) > BUDGET:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        stats = ", ".join(
            '"%s" (%d)' % (l, c) for l, c in self.label_counts.most_common()
        ) or "(unknown)"
        prompt = PROMPT.format(stats=stats, examples=self._format(), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            b = self.by_label[ex["target"]]
            b.append(ex)
            if len(b) > 3 * self.keep:
                b[:] = self._medoids(ex["target"]) + b[-self.keep :]
                b[:] = b[-3 * self.keep :]
            self.label_counts[ex["target"]] += 1

    def get_context_length(self) -> int:
        return len(self._format())

    def get_state(self) -> str:
        return json.dumps({"by_label": self.by_label, "label_counts": dict(self.label_counts)})

    def set_state(self, state: str) -> None:
        d = json.loads(state)
        self.by_label = defaultdict(list, {k: v for k, v in d.get("by_label", {}).items()})
        self.label_counts = Counter(d.get("label_counts", {}))
