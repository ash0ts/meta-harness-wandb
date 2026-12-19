"""Covering-set label prototypes: nearest-centroid label shortlist + exemplar vote.

First shortlists labels by centroid similarity to the query, then picks the
best exemplar(s) per shortlisted label, guaranteeing every training label
appears at least once before backfilling with more near-matches.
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
    grams = [compact[i:i + 4] for i in range(max(0, len(compact) - 3))]
    return words + grams


class CoveringLabelPrototypesMemory(MemorySystem):

    def __init__(self, llm: LLMCallable, shortlist: int = 6) -> None:
        super().__init__(llm)
        self.shortlist = shortlist
        self.examples: list[dict[str, str]] = []

    def _index(self) -> None:
        self.docs = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        n = max(1, len(self.docs))
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}
        self.vecs = []
        for d in self.docs:
            tf = Counter(d)
            self.vecs.append({t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()})
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.vecs]
        self.by_label: dict[str, list[int]] = {}
        for i, e in enumerate(self.examples):
            self.by_label.setdefault(e["target"], []).append(i)

    def _qvec(self, text: str) -> tuple[dict[str, float], float]:
        tf = Counter(_tokens(text))
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        return vec, math.sqrt(sum(v * v for v in vec.values())) or 1.0

    def _examples_text(self, input: str, budget: int) -> str:
        if not self.examples:
            return ""
        self._index()
        qv, qn = self._qvec(input)

        def sim(vec, norm):
            return sum(v * qv.get(t, 0.0) for t, v in vec.items()) / (norm * qn)

        # label centroids
        labs, csims = [], []
        for lab, idxs in self.by_label.items():
            acc: Counter = Counter()
            for i in idxs:
                for t, v in self.vecs[i].items():
                    acc[t] += v
            cen = {t: v / len(idxs) for t, v in acc.items()}
            cn = math.sqrt(sum(v * v for v in cen.values())) or 1.0
            labs.append(lab)
            csims.append(sim(cen, cn))
        short = [l for _, l in sorted(zip(csims, labs), key=lambda x: -x[0])][: self.shortlist]

        ex_sims = [sim(self.vecs[i], self.norms[i]) for i in range(len(self.examples))]
        chosen: list[int] = []
        seen: set[int] = set()
        used = 0

        def part(i):
            e = self.examples[i]
            return f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"

        # 1-2 best exemplars per shortlisted label
        for lab in short:
            idxs = sorted(self.by_label[lab], key=lambda i: -ex_sims[i])
            for i in idxs[:2]:
                if i in seen:
                    continue
                p = part(i)
                if used + len(p) + 2 <= budget:
                    chosen.append(i)
                    seen.add(i)
                    used += len(p) + 2
        # cover every label once
        covered = {self.examples[i]["target"] for i in chosen}
        for lab in self.by_label:
            if lab in covered:
                continue
            idxs = sorted(self.by_label[lab], key=lambda i: -ex_sims[i])
            for i in idxs:
                p = part(i)
                if used + len(p) + 2 <= budget:
                    chosen.append(i)
                    seen.add(i)
                    used += len(p) + 2
                    covered.add(lab)
                    break
        # backfill with global top matches (skip oversized)
        order = sorted(range(len(self.examples)), key=lambda i: -ex_sims[i])
        for i in order:
            if i in seen:
                continue
            p = part(i)
            if used + len(p) + 2 > budget:
                continue
            chosen.append(i)
            seen.add(i)
            used += len(p) + 2
        final = sorted(chosen, key=lambda i: _stable_seed(self.examples[i]["input"] + input))
        return "\n\n".join(part(i) for i in final)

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
