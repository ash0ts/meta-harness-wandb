"""Label-Prototype Memory - build a token centroid per label during learning,
then at predict time select the most central (representative) examples for
each label, ensuring balanced label coverage in the prompt.

Mechanism: per-label centroid vectors over token frequencies; rank each stored
example by cosine similarity to its own label centroid; interleave labels
round-robin so every label is represented in the demonstrations.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL = 6

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _tf(text: str) -> dict[str, int]:
    return Counter(_TOKEN_RE.findall(text.lower()))


def _cos(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    num = sum(v * b.get(k, 0) for k, v in a.items())
    da = sum(v * v for v in a.values())
    db = sum(v * v for v in b.values())
    if da == 0 or db == 0:
        return 0.0
    return num / (math.sqrt(da) * math.sqrt(db))


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label: int = PER_LABEL) -> None:
        super().__init__(llm)
        self.per_label = per_label
        self.examples: list[dict[str, Any]] = []
        self.centroids: dict[str, dict[str, int]] = {}

    def _rebuild_centroids(self) -> None:
        buckets: dict[str, list[dict[str, int]]] = defaultdict(list)
        for ex in self.examples:
            buckets[ex["target"]].append(ex["tf"])
        self.centroids = {}
        for label, tfs in buckets.items():
            c: Counter = Counter()
            for tf in tfs:
                c.update(tf)
            n = len(tfs)
            self.centroids[label] = {k: v // n for k, v in c.items()}

    def _select(self) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in self.examples:
            cent = self.centroids.get(ex["target"], {})
            ex["centrality"] = _cos(ex["tf"], cent)
            by_label[ex["target"]].append(ex)
        for label in by_label:
            by_label[label].sort(key=lambda e: e["centrality"], reverse=True)

        # Round-robin across labels, most central first.
        ordered: list[dict[str, Any]] = []
        iters = [iter(lst[: self.per_label]) for lst in by_label.values()]
        while iters:
            next_round = []
            for it in iters:
                ex = next(it, None)
                if ex is not None:
                    ordered.append(ex)
                    next_round.append(it)
            iters = next_round

        # Budget fill, skipping oversized examples.
        selected: list[dict[str, Any]] = []
        used = 0
        for ex in ordered:
            n = len(f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}") + 2
            if used + n > MAX_CHARS:
                continue
            selected.append(ex)
            used += n
        # Backfill remaining budget with leftover examples (unrepresented labels first).
        chosen_ids = {id(e) for e in selected}
        seen_labels = {e["target"] for e in selected}
        for ex in self.examples:
            if id(ex) in chosen_ids:
                continue
            n = len(f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}") + 2
            if used + n > MAX_CHARS:
                continue
            if ex["target"] in seen_labels and used + n > MAX_CHARS * 0.85:
                continue
            selected.append(ex)
            used += n
            seen_labels.add(ex["target"])
        return selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select()
        section = "\n\n".join(
            f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}" for e in selected
        )
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_selected": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({
                "input": r["input"],
                "raw_question": q,
                "target": r["ground_truth"],
                "tf": dict(_tf(q)),
            })
        self._rebuild_centroids()

    def get_context_length(self) -> int:
        return sum(
            len(f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}") + 2
            for e in self._select()
        )

    def get_state(self) -> str:
        return json.dumps({
            "examples": [
                {k: v for k, v in e.items() if k != "centrality"}
                for e in self.examples
            ],
            "centroids": {k: dict(v) for k, v in self.centroids.items()},
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.centroids = {
            k: dict(v) for k, v in data.get("centroids", {}).items()
        }
