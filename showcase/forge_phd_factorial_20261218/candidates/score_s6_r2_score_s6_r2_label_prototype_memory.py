"""Label-prototype nearest-class MemorySystem.

Builds a centroid prototype per label from stored examples (character n-gram
TF vectors), classifies the query by cosine similarity to prototypes, and
injects the nearest examples of the predicted label (plus runner-up label)
as demonstrations. Stdlib only; no LLM calls during learning.
"""

import json
import math
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _vec(text: str) -> dict[str, float]:
    toks = _TOKEN_RE.findall(text.lower())
    v = defaultdict(float)
    for i in range(len(toks) - 1):
        v[" ".join(toks[i : i + 2])] += 1.0
    for t in toks:
        v[t] += 0.5
    return dict(v)


def _cos(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(x * x for x in a.values()))
    nb = math.sqrt(sum(x * x for x in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class LabelPrototypeMemory(MemorySystem):
    """Nearest-prototype selection of demonstrations."""

    def __init__(self, llm: LLMCallable, per_label: int = 8, alt_labels: int = 1) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.alt_labels = alt_labels
        self.examples: list[dict[str, Any]] = []
        self._protos: dict[str, dict[str, float]] = {}
        self._dirty = True

    def _build(self) -> None:
        groups: dict[str, list[dict[str, float]]] = defaultdict(list)
        for ex in self.examples:
            groups[ex["target"]].append(ex["vec"])
        protos: dict[str, dict[str, float]] = {}
        for lab, vs in groups.items():
            acc: dict[str, float] = defaultdict(float)
            for v in vs:
                for k, x in v.items():
                    acc[k] += x
            n = float(len(vs))
            protos[lab] = {k: x / n for k, x in acc.items()}
        self._protos = protos
        self._dirty = False

    def _rank_labels(self, qvec: dict[str, float]) -> list[str]:
        if self._dirty:
            self._build()
        sims = sorted(
            ((lab, _cos(qvec, p)) for lab, p in self._protos.items()),
            key=lambda x: -x[1],
        )
        return [lab for lab, _ in sims]

    def _format(self, selected: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        qvec = _vec(input)
        labels = self._rank_labels(qvec) if self.examples else []
        chosen: list[dict[str, Any]] = []
        for lab in labels[: self.alt_labels + 1]:
            pool = [e for e in self.examples if e["target"] == lab]
            pool.sort(key=lambda e: -_cos(qvec, e["vec"]))
            chosen.extend(pool[: self.per_label])
        section = self._format(chosen)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            ex["vec"] = _vec(ex.get("raw_question", ex["input"]))
            self.examples.append(ex)
        self._dirty = True

    def get_context_length(self) -> int:
        return len(self._format(self.examples[-self.per_label * 3 :]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._dirty = True
