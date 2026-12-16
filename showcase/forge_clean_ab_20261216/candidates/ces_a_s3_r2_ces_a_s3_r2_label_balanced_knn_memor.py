"""Per-label balanced nearest-neighbor memory.

Retrieves the nearest training examples per label (a fixed number from
each observed label), so every candidate class stays represented in the
demonstrations, plus an explicit label inventory line. Similarity uses
word/character-set overlap (Jaccard-style) which is cheap and robust.
"""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PER_LABEL_K = 3


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) | set(text.lower())


class LabelBalancedKnnMemory(MemorySystem):
    """Retrieve nearest examples per label, plus a label inventory."""

    def __init__(self, llm: LLMCallable, per_label_k: int = PER_LABEL_K) -> None:
        super().__init__(llm)
        self.per_label_k = per_label_k
        self.examples: list[dict[str, str]] = []
        self._toks: list[set[str]] = []
        self._labels: list[str] = []

    def _rebuild_index(self) -> None:
        self._toks = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        self._labels = [e["target"] for e in self.examples]

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(input)
        per_label: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for i, t in enumerate(self._toks):
            inter = len(q & t)
            score = inter / (len(q) + len(t) - inter) if inter else 0.0
            per_label[self._labels[i]].append((score, i))
        chosen = []
        for label, lst in per_label.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            chosen.extend(i for _, i in lst[: self.per_label_k])
        return [self.examples[i] for i in chosen]

    def _format(self, input: str) -> str:
        chosen = self._retrieve(input)
        if not chosen:
            return ""
        labels = sorted(set(self._labels))
        lines = ["Known possible answers: " + " | ".join(labels), ""]
        total = len(lines[0])
        for ex in chosen:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            lines.append(part)
            total += len(part) + 2
        return "\n\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._format(input)
        prompt = (
            "Solve the problem below based on the examples provided.\n\n"
            f"{section}\n\n**Problem:**\n{input}\n\n"
            "**Instructions:**\n"
            "- Follow the patterns shown in the examples above\n"
            "- Prefer answers from the known answer inventory when applicable\n"
            "- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        return len(self._format(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
