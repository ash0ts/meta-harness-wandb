"""TF-IDF centroid retrieval memory.

Learns per-class TF-IDF centroids over training inputs; at predict time
retrieves the most similar examples to the query via cosine similarity
against class centroids plus individual example vectors.
"""

import hashlib
import json
import math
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


class TfidfCentroidMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 20) -> None:
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.idf: dict[str, float] = {}
        self.centroids: dict[str, dict[str, float]] = {}

    def _build_idf(self) -> None:
        df: dict[str, int] = {}
        for ex in self.examples:
            for tok in set(_tokenize(ex.get("raw_question", ex["input"]))):
                df[tok] = df.get(tok, 0) + 1
        n = max(1, len(self.examples))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _vec(self, text: str) -> dict[str, float]:
        toks = _tokenize(text)
        if not toks:
            return {}
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        return {t: (c / len(toks)) * self.idf.get(t, 1.0) for t, c in tf.items()}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._build_idf()
        # per-class centroids
        acc: dict[str, dict[str, float]] = {}
        cnt: dict[str, int] = {}
        for ex in self.examples:
            v = self._vec(ex.get("raw_question", ex["input"]))
            lab = ex["target"]
            cnt[lab] = cnt.get(lab, 0) + 1
            a = acc.setdefault(lab, {})
            for t, w in v.items():
                a[t] = a.get(t, 0.0) + w
        self.centroids = {lab: {t: w / cnt[lab] for t, w in a.items()} for lab, a in acc.items()}

    def _cosine(self, a: dict[str, float], b: dict[str, float]) -> float:
        na = math.sqrt(sum(w * w for w in a.values()))
        nb = math.sqrt(sum(w * w for w in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        num = sum(w * b.get(t, 0.0) for t, w in a.items())
        return num / (na * nb)

    def _select(self, query: str, seed: int) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qv = self._vec(query)
        scored = []
        for ex in self.examples:
            ev = self._vec(ex.get("raw_question", ex["input"]))
            scored.append((self._cosine(qv, ev), ex))
        scored.sort(key=lambda p: -p[0])
        picked, total = [], 0
        for _, ex in scored:
            part = f"Q: {ex.get('raw_question', ex['input'])}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            picked.append(part)
            total += len(part) + 2
            if len(picked) >= self.max_examples:
                break
        rng = random.Random(seed)
        rng.shuffle(picked)
        return picked

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        parts = self._select(input, seed)
        section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def get_context_length(self) -> int:
        return len("\n\n".join(self._select("example", 0)))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "idf": self.idf, "centroids": self.centroids})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.idf = data.get("idf", {})
        self.centroids = data.get("centroids", {})
