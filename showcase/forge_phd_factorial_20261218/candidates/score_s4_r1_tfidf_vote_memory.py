"""TfidfVoteMemory - TF-IDF weighted retrieval plus learned label priors.

Computes IDF over training examples, retrieves demos by TF-IDF cosine
similarity, and augments the prompt with the empirical label distribution
so the model can use frequency priors as a hint.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

Observed label distribution among examples: {label_priors}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", text.lower()) if len(t) > 1]


class TfidfVoteMemory(MemorySystem):
    """TF-IDF retrieval of demonstrations plus label prior hint."""

    def __init__(self, llm: LLMCallable, k: int = 15) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.label_counts: dict[str, int] = {}

    def _update_stats(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for t in set(ex["tokens"]):
                df[t] = df.get(t, 0) + 1
        n = max(len(self.examples), 1)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.label_counts = {}
        for ex in self.examples:
            self.label_counts[ex["target"]] = \
                self.label_counts.get(ex["target"], 0) + 1
        for ex in self.examples:
            ex["norm"] = math.sqrt(sum(
                (c * self.idf.get(t, 1.0)) ** 2 for t, c in ex["tf"].items()))

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q_counts: dict[str, int] = {}
        for t in _tokenize(input):
            q_counts[t] = q_counts.get(t, 0) + 1
        q_norm = math.sqrt(sum(
            (c * self.idf.get(t, 1.0)) ** 2 for t, c in q_counts.items())) or 1.0
        scored = []
        for ex in self.examples:
            dot = sum(c * ex["tf"][t] * self.idf.get(t, 0.0) ** 2
                      for t, c in q_counts.items() if t in ex["tf"])
            score = dot / (q_norm * ex.get("norm", 1.0)) if ex.get("norm") else 0.0
            scored.append((score, ex))
        scored.sort(key=lambda s: -s[0])
        return [ex for _, ex in scored[: self.k]]

    def _format_examples(self, input: str) -> str:
        parts, total = [], 0
        for ex in self._retrieve(input):
            part = f"Q: {ex['text']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _priors_text(self) -> str:
        if not self.label_counts:
            return "unknown"
        total = sum(self.label_counts.values())
        return ", ".join(f"{lbl}: {c / total:.2f}"
                         for lbl, c in sorted(self.label_counts.items()))

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input),
            label_priors=self._priors_text(), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response,
                        "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            text = r.get("raw_question", r["input"])
            tokens = _tokenize(text)
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.examples.append({"text": text, "tokens": tokens,
                                  "tf": tf, "target": str(r["ground_truth"])})
        self._update_stats()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        sample = self.examples[0]["text"]
        return min(len(self._format_examples(sample))
                   + len(self._priors_text()), MAX_CHARS)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "idf": self.idf,
                           "label_counts": self.label_counts})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
        self.label_counts = data.get("label_counts", {})
        self._update_stats()
