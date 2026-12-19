"""Hybrid memory: per-label centroid similarity blended with kNN example scores.

Ranks training examples by a blend of (a) tf-idf cosine to the query and
(b) similarity to the query's nearest label centroid, then backfills the
remaining character budget with label-diverse extra examples.
"""

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
WORD_RE = re.compile(r"[a-zA-Z0-9]+")

PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _tokens(text: str) -> list[str]:
    words = [w.lower() for w in WORD_RE.findall(text)]
    compact = re.sub(r"\s+", "", text.lower())
    grams = [compact[i:i + 3] for i in range(max(0, len(compact) - 2))]
    return words + grams


class HybridCentroidKnnMemory(MemorySystem):

    def __init__(self, llm: LLMCallable, k: int = 12) -> None:
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []

    def _build(self) -> None:
        self.docs = [[_tokens(e.get("raw_question", e["input"]))] for e in self.examples]
        self.docs = [d[0] for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = max(1, len(self.docs))
        self.idf = {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}
        self.vecs = []
        for d in self.docs:
            tf = Counter(d)
            self.vecs.append({t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()})
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.vecs]
        # label centroids
        by_label: dict[str, list[int]] = {}
        for i, e in enumerate(self.examples):
            by_label.setdefault(e["target"], []).append(i)
        self.centroids: dict[str, dict[str, float]] = {}
        self.cent_norms: dict[str, float] = {}
        for lab, idxs in by_label.items():
            acc: dict[str, float] = Counter()
            for i in idxs:
                for t, v in self.vecs[i].items():
                    acc[t] += v
            m = float(len(idxs))
            self.centroids[lab] = {t: v / m for t, v in acc.items()}
            self.cent_norms[lab] = math.sqrt(sum(v * v for v in self.centroids[lab].values())) or 1.0

    def _query_vec(self, text: str) -> tuple[dict[str, float], float]:
        tf = Counter(_tokens(text))
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return vec, norm

    def _select(self, input: str, budget: int) -> list[int]:
        self._build()
        qv, qn = self._query_vec(input)
        sims = []
        for i, vec in enumerate(self.vecs):
            dot = sum(v * qv.get(t, 0.0) for t, v in vec.items())
            sims.append(dot / (self.norms[i] * qn))
        # centroid scores per label
        csims = {}
        for lab, cen in self.centroids.items():
            dot = sum(v * qv.get(t, 0.0) for t, v in cen.items())
            csims[lab] = dot / (self.cent_norms[lab] * qn)
        order = sorted(range(len(self.examples)), key=lambda i: -sims[i])
        knn = order[: self.k]
        # blended score: example sim + its label's centroid sim
        def blend(i):
            return sims[i] + csims.get(self.examples[i]["target"], 0.0)
        ranked = sorted(range(len(self.examples)), key=lambda i: -blend(i))
        chosen: list[int] = []
        seen: set[int] = set()
        used = 0
        labels_present: set[str] = set()
        def fits(i):
            e = self.examples[i]
            part = f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            return used + len(part) + 2 <= budget, part
        for i in ranked:
            if len(chosen) >= self.k + 8:
                break
            ok, part = fits(i)
            if ok and i not in seen:
                chosen.append(i)
                seen.add(i)
        if not chosen:
            return []
        used = sum(len(f"Q: {self.examples[i].get('raw_question', self.examples[i]['input'])}\nA: {self.examples[i]['target']}") + 2 for i in chosen)
        labels_present = {self.examples[i]["target"] for i in chosen}
        # backfill: prefer labels not yet represented
        for i in ranked:
            if i in seen:
                continue
            e = self.examples[i]
            part = f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            if used + len(part) + 2 > budget:
                continue
            if e["target"] not in labels_present:
                chosen.append(i)
                seen.add(i)
                labels_present.add(e["target"])
                used += len(part) + 2
        for i in ranked:
            if i in seen:
                continue
            e = self.examples[i]
            part = f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"
            if used + len(part) + 2 > budget:
                continue
            chosen.append(i)
            seen.add(i)
            used += len(part) + 2
        rng = sorted(chosen, key=lambda i: _stable_seed(self.examples[i]["input"] + input))
        return rng

    def _examples_text(self, input: str, budget: int) -> str:
        if not self.examples:
            return ""
        idxs = self._select(input, budget)
        parts = []
        for i in idxs:
            e = self.examples[i]
            parts.append(f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}")
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        ex = self._examples_text(input, MAX_CHARS - 800)
        prompt = PROMPT.format(examples=ex, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            e = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                e["raw_question"] = r["raw_question"]
            self.examples.append(e)

    def get_context_length(self) -> int:
        return len(self._examples_text("probe", MAX_CHARS - 800)) if self.examples else 0

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
