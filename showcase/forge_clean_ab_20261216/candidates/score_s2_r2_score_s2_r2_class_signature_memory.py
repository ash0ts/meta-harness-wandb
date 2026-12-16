"""Class-balanced hardest-margin exemplar memory.

For each class, keeps examples whose tokens are most distinctive of that
class (high class-precision keywords), yielding a compact, class-balanced
demonstration set. Retrieval is per-query via token overlap with stored
signatures.
"""

import hashlib
import json
import random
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


def _tokenize(text: str) -> list[str]:
    return [t for t in text.lower().split() if t.isalnum()]


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class ClassSignatureMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_class: int = 4) -> None:
        super().__init__(llm)
        self.per_class = per_class
        self.examples: list[dict[str, str]] = []
        self.signatures: dict[str, dict[str, float]] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        # token -> class distribution
        tok_class: dict[str, dict[str, int]] = {}
        class_count: dict[str, int] = {}
        for ex in self.examples:
            lab = ex["target"]
            class_count[lab] = class_count.get(lab, 0) + 1
            for tok in set(_tokenize(ex.get("raw_question", ex["input"]))):
                tok_class.setdefault(tok, {})
                tok_class[tok][lab] = tok_class[tok].get(lab, 0) + 1
        # signature: tokens with class purity > 0.7 and count >= 2
        self.signatures = {}
        for tok, dist in tok_class.items():
            total = sum(dist.values())
            if total < 2:
                continue
            lab, c = max(dist.items(), key=lambda p: p[1])
            if c / total > 0.7:
                self.signatures.setdefault(lab, {})[tok] = c / total

    def _score(self, text: str, lab: str) -> float:
        sig = self.signatures.get(lab, {})
        toks = set(_tokenize(text))
        return sum(sig.get(t, 0.0) for t in toks)

    def _select(self, query: str, seed: int) -> list[dict[str, str]]:
        if not self.examples:
            return []
        by_class: dict[str, list[tuple[float, dict[str, str]]]] = {}
        for ex in self.examples:
            s = self._score(ex.get("raw_question", ex["input"]), ex["target"])
            s += self._score(query, ex["target"]) * 0.5
            by_class.setdefault(ex["target"], []).append((s, ex))
        picked = []
        for lab, lst in by_class.items():
            lst.sort(key=lambda p: -p[0])
            picked.extend(lst[: self.per_class])
        rng = random.Random(seed)
        rng.shuffle(picked)
        parts, total = [], 0
        for _, ex in picked:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return parts

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        section = "\n\n".join(self._select(input, seed))
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len("\n\n".join(self._select("example", 0)))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "signatures": self.signatures})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.signatures = data.get("signatures", {})
