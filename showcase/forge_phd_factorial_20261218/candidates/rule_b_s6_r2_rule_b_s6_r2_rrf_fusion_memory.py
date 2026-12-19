"""Reciprocal-rank fusion memory.

Fuses token-overlap and character n-gram rankings of stored examples, and
injects a label inventory section so the model knows the answer space.
"""

import json
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
RRF_K = 60
TOP_K = 40

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Known possible answers:**
{label_section}

**Problem:**
{input}

**Instructions:**
- The answer must match the exact format of one of the known possible answers when applicable
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> Counter:
    return Counter(w for w in text.lower().split() if w)


def _ngrams(text: str) -> set:
    t = "".join(text.split())
    return {t[i:i + 3] for i in range(max(len(t) - 2, 0))} if len(t) >= 3 else ({t} if t else set())


class RRFFusionMemory(MemorySystem):
    """Fuse two retrievers via reciprocal rank fusion."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._toks: list[Counter] = []
        self._grams: list[set] = []
        self._labels: list[str] = []

    def _rank(self, input: str) -> list[int]:
        q_t = _tokens(input)
        q_g = _ngrams(input)
        tok_scores = []
        gram_scores = []
        for i in range(len(self.examples)):
            inter = sum((q_t & self._toks[i]).values())
            union = sum((q_t | self._toks[i]).values())
            tok_scores.append(inter / union if union else 0.0)
            g = self._grams[i]
            if q_g and g:
                u = len(q_g | g)
                gram_scores.append(len(q_g & g) / u if u else 0.0)
            else:
                gram_scores.append(0.0)
        tok_order = sorted(range(len(self.examples)), key=lambda i: -tok_scores[i])
        gram_order = sorted(range(len(self.examples)), key=lambda i: -gram_scores[i])
        rrf = {}
        for rank, i in enumerate(tok_order):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, i in enumerate(gram_order):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(rrf, key=lambda i: -rrf[i])

    def _build(self, input: str) -> str:
        if not self.examples:
            return ""
        ranked = self._rank(input)
        label_counts = Counter(e["target"] for e in self.examples)
        label_section = "\n".join(f"- {lab}" for lab in sorted(label_counts)[:200])
        budget = MAX_CHARS - len(label_section) - 200

        parts: list[str] = []
        total = 0
        used_labels: Counter = Counter()

        def add(ex: dict) -> None:
            nonlocal total
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) + 2 <= budget:
                parts.append(part)
                total += len(part) + 2
                used_labels[ex["target"]] += 1

        for idx in ranked[:TOP_K]:
            add(self.examples[idx])
        for idx in ranked[TOP_K:]:
            if self.examples[idx]["target"] not in used_labels:
                add(self.examples[idx])
        for idx in ranked[TOP_K:]:
            add(self.examples[idx])
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._build(input)
        labels = sorted({e["target"] for e in self.examples})[:200]
        prompt = PROMPT_TEMPLATE.format(
            examples_section=section,
            label_section="\n".join(f"- {l}" for l in labels) or "(none)",
            input=input,
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            key = ex.get("raw_question", ex["input"])
            self._toks.append(_tokens(key))
            self._grams.append(_ngrams(key))

    def get_context_length(self) -> int:
        return len(self._build(""))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._toks = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        self._grams = [_ngrams(e.get("raw_question", e["input"])) for e in self.examples]
