"""Label-Balanced Memory - per-label diverse exemplar selection."""

import json
import re
from collections import defaultdict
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


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class LabelBalancedMemory(MemorySystem):
    """Build a label-balanced, diverse exemplar set; similar-query boosting at predict."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._core: list[dict[str, Any]] = []
        self._dirty = True

    def _build_core(self) -> None:
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in self.examples:
            by_label[ex["target"]].append(ex)
        core: list[dict[str, Any]] = []
        per_label = max(2, 30 // max(1, len(by_label)))
        for _, exs in by_label.items():
            selected: list[dict[str, Any]] = []
            toks_sel: list[set[str]] = []
            for ex in exs:
                if len(selected) >= per_label:
                    break
                t = _tokens(ex.get("raw_question", ex["input"]))
                if not selected:
                    selected.append(ex)
                    toks_sel.append(t)
                    continue
                min_sim = min((len(t & s) / max(1, len(t | s))) for s in toks_sel)
                if min_sim < 0.6:
                    selected.append(ex)
                    toks_sel.append(t)
            core.extend(selected)
        self._core = core
        self._dirty = False

    def _format(self, input: str) -> str:
        if not self.examples:
            return ""
        if self._dirty:
            self._build_core()
        qt = _tokens(input)

        def sim(ex: dict[str, Any]) -> float:
            t = _tokens(ex.get("raw_question", ex["input"]))
            return len(t & qt) / max(1, len(t | qt))

        ranked = sorted(self._core, key=sim, reverse=True)
        parts: list[str] = []
        used = 0
        seen_labels: set[str] = set()
        chosen: list[tuple[str, str]] = []
        chosen_ids: set[int] = set()
        for ex in ranked:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if used + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append((part, ex["target"]))
            chosen_ids.add(id(ex))
            used += len(part) + 2
            seen_labels.add(ex["target"])
        # Backfill with remaining examples, missing labels first.
        for ex in self.examples:
            if ex["target"] in seen_labels or id(ex) in chosen_ids:
                continue
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if used + len(part) + 2 > MAX_CHARS:
                continue
            chosen.append((part, ex["target"]))
            chosen_ids.add(id(ex))
            used += len(part) + 2
            seen_labels.add(ex["target"])
        return "\n\n".join(p for p, _ in chosen)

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
