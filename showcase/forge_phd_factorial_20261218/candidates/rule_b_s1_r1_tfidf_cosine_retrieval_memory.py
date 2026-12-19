"""TF-IDF cosine similarity retrieval memory.

Learns IDF weights over training examples during learn_from_batch (stdlib only,
zero LLM calls). At predict time, retrieves examples most similar to the input
by TF-IDF cosine similarity, then backfills remaining character budget with
examples covering labels not yet represented.
"""

import json
import math
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class TfIdfCosineRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        df: Counter = Counter()
        for ex in self.examples:
            for tok in set(_tokenize(ex.get("raw_question", ex["input"]))):
                df[tok] += 1
        n = max(1, len(self.examples))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _vec(self, text: str) -> dict[str, float]:
        tf = Counter(_tokenize(text))
        out = {}
        for tok, c in tf.items():
            w = (1.0 + math.log(c)) * self.idf.get(tok, 1.0)
            if w > 0:
                out[tok] = w
        norm = math.sqrt(sum(v * v for v in out.values())) or 1.0
        return {t: v / norm for t, v in out.items()}

    @staticmethod
    def _cos(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(t, 0.0) for t, v in a.items())

    def _build_prompt(self, input: str) -> str:
        if not self.examples:
            return PROMPT_TEMPLATE.format(examples_section="", input=input)
        q_vec = self._vec(input)
        scored = []
        for ex in self.examples:
            q = ex.get("raw_question", ex["input"])
            scored.append((self._cos(q_vec, self._vec(q)), ex))
        scored.sort(key=lambda p: -p[0])
        parts: list[str] = []
        total = 0
        used_labels: set[str] = set()
        chosen = []
        for _, ex in scored:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            used_labels.add(str(ex["target"]))
            chosen.append(ex)
        # Backfill: prioritize examples with labels not yet represented.
        for ex in scored:
            e = ex[1]
            if e in chosen:
                continue
            if str(e["target"]) in used_labels:
                continue
            part = f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            if total + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
            used_labels.add(str(e["target"]))
            chosen.append(e)
        return PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(parts), input=input
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._build_prompt(input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_idf()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return min(
            MAX_CHARS,
            sum(
                len(f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}") + 2
                for e in self.examples
            ),
        )

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "idf": self.idf})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
