"""Label-prototype centroid routing: classify input to nearest label centroid,
then retrieve examples from that label (plus global nearest neighbors)."""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_tok = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")


def _features(text: str) -> dict[str, float]:
    tf: dict[str, float] = {}
    toks = _tok.findall(text.lower())
    for t in toks:
        tf[t] = tf.get(t, 0.0) + 1.0
    for i in range(len(toks) - 1):
        bg = toks[i] + "_" + toks[i + 1]
        tf[bg] = tf.get(bg, 0.0) + 0.5
    return tf


def _norm(v: dict[str, float]) -> dict[str, float]:
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / n for t, x in v.items()}


def _cos(a: dict[str, float], b: dict[str, float]) -> float:
    small, big = (a, b) if len(a) < len(b) else (b, a)
    return sum(x * big.get(t, 0.0) for t, x in small.items())


class LabelCentroidRoutingMemory(MemorySystem):
    """Route to nearest label centroid, retrieve same-label + nearest examples."""

    def __init__(self, llm: LLMCallable, per_label: int = 12, global_k: int = 15) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.global_k = global_k
        self.examples: list[dict[str, str]] = []
        self._vecs: list[dict[str, float]] = []
        self._centroids: dict[str, dict[str, float]] = {}

    def _rebuild(self) -> None:
        self._vecs = []
        for ex in self.examples:
            self._vecs.append(_norm(_features(ex.get("raw_question", ex["input"]))))
        acc: dict[str, dict[str, float]] = {}
        for ex, v in zip(self.examples, self._vecs):
            c = acc.setdefault(ex["target"], {})
            for t, x in v.items():
                c[t] = c.get(t, 0.0) + x
        self._centroids = {lab: _norm(c) for lab, c in acc.items()}

    def _top_labels(self, qv: dict[str, float], n: int) -> list[str]:
        scored = sorted(
            ((lab, _cos(qv, c)) for lab, c in self._centroids.items()),
            key=lambda p: -p[1],
        )
        return [lab for lab, _ in scored[:n]]

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        if len(self._vecs) != len(self.examples):
            self._rebuild()
        qv = _norm(_features(input))
        labels = self._top_labels(qv, 3)
        idxs = [i for i, ex in enumerate(self.examples) if ex["target"] in labels]
        sims = sorted(idxs, key=lambda i: -_cos(qv, self._vecs[i]))
        chosen: list[int] = []
        per: dict[str, int] = {}
        for i in sims:
            lab = self.examples[i]["target"]
            if per.get(lab, 0) < self.per_label:
                chosen.append(i)
                per[lab] = per.get(lab, 0) + 1
        # global nearest neighbors not already chosen
        gs = sorted(range(len(self.examples)), key=lambda i: -_cos(qv, self._vecs[i]))
        for i in gs[: self.global_k]:
            if i not in chosen:
                chosen.append(i)
        # backfill: unrepresented labels first, then rest, skip oversized
        seen_labs = {self.examples[i]["target"] for i in chosen}
        for lab in self._centroids:
            if lab not in seen_labs:
                for i, ex in enumerate(self.examples):
                    if ex["target"] == lab:
                        chosen.append(i)
                        break
        parts, total = [], 0
        setc = set(chosen)
        for lab in list(seen_labs) + [l for l in self._centroids if l not in seen_labs]:
            for i, ex in enumerate(self.examples):
                if ex["target"] != lab or i not in setc:
                    continue
                q = ex.get("raw_question", ex["input"])
                part = f"Q: {q}\nA: {ex['target']}"
                if total + len(part) + 2 > MAX_CHARS:
                    continue
                parts.append(part)
                total += len(part) + 2
        for i, ex in enumerate(self.examples):
            if i in setc:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(examples=self._examples_section(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._vecs = []
        self._centroids = {}

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._vecs = []
        self._centroids = {}
