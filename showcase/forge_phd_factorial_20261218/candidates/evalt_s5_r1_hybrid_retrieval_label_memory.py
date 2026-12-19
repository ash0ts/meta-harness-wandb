"""Hybrid Retrieval + Label-Prior Memory.

Combines two mechanisms: (1) an explicit list of known valid answers
extracted from training data, and (2) TF-IDF nearest-neighbor retrieval
of the most similar training examples as demonstrations. Similar examples
are retrieved among those sharing labels observed in the nearest neighbors,
biasing demonstrations toward plausible answers for the query.
"""

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below.

**Known possible answers (prefer these exact answers):**
{label_list}

**Most similar solved examples:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples
- Prefer an answer from the known possible answers list, matching spelling and format exactly
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetrievalLabelMemory(MemorySystem):
    """TF-IDF retrieval demonstrations plus explicit label vocabulary."""

    def __init__(self, llm: LLMCallable, top_k: int = 12) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, str]] = []
        self.doc_tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def _rebuild_idf(self) -> None:
        n = len(self.examples)
        self.idf = (
            {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in self.df.items()}
            if n
            else {}
        )

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        vec = {t: c * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def _index(self, ex: dict[str, str]) -> dict[str, int]:
        tf: dict[str, int] = {}
        for t in _tokenize(ex.get("raw_question", ex["input"])):
            tf[t] = tf.get(t, 0) + 1
        self.doc_tf.append(tf)
        for t in tf:
            self.df[t] = self.df.get(t, 0) + 1
        return tf

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._index(ex)
        self._rebuild_idf()

    def _retrieve(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q_vec = self._vec(_tokenize(input))
        scores = []
        for idx, tf in enumerate(self.doc_tf):
            s = sum(
                w * tf.get(t, 0) * self.idf.get(t, 1.0)
                for t, w in q_vec.items()
                if tf.get(t)
            )
            scores.append((s, idx))
        scores.sort(key=lambda x: (-x[0], x[1]))
        top = [self.examples[i] for s, i in scores[: self.top_k] if s > 0]
        if not top:
            top = self.examples[-self.top_k :]
        # bias: add one extra example per label seen among nearest neighbors
        seen: dict[str, None] = {}
        for ex in top:
            seen.setdefault(ex["target"], None)
        for label in list(seen)[:5]:
            for ex in reversed(self.examples):
                if ex["target"] == label and ex not in top:
                    top.append(ex)
                    break
        return top

    def _labels(self) -> list[str]:
        seen: dict[str, None] = {}
        for ex in self.examples:
            seen.setdefault(ex["target"], None)
        return list(seen.keys())

    def _format_examples(self, exs: list[dict[str, str]], budget: int) -> str:
        parts, total = [], 0
        for ex in exs:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > budget:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        labels = self._labels()
        label_list = "\n".join(f"- {l}" for l in labels)
        examples_section = self._format_examples(
            self._retrieve(input), MAX_CHARS - 2000 - len(label_list) - len(input)
        )
        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return len(self._format_examples(self._retrieve(self.examples[-1]["input"]), MAX_CHARS))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_tf, self.df = [], {}
        for ex in self.examples:
            self._index(ex)
        self._rebuild_idf()
