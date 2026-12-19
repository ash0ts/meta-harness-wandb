"""BM25-ranked retrieval over character n-grams plus word tokens.

Scores training examples against the query with a BM25 variant over a
combined word/char-gram vocabulary (robust for both Latin and CJK text),
then backfills remaining budget with label-diverse examples.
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
    grams = [compact[i:i + 2] for i in range(max(0, len(compact) - 1))]
    return words + grams


class Bm25NgramRankerMemory(MemorySystem):

    def __init__(self, llm: LLMCallable, k: int = 14, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(llm)
        self.k = k
        self.k1 = k1
        self.b = b
        self.examples: list[dict[str, str]] = []
        self._indexed = False

    def _index(self) -> None:
        self.docs = [_tokens(e.get("raw_question", e["input"])) for e in self.examples]
        n = max(1, len(self.docs))
        self.avgdl = sum(len(d) for d in self.docs) / n
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        self.tfs = [Counter(d) for d in self.docs]
        self._indexed = True

    def _scores(self, input: str) -> list[float]:
        if not self._indexed:
            self._index()
        qt = _tokens(input)
        qtf = Counter(qt)
        scores = []
        for i, tf in enumerate(self.tfs):
            dl = len(self.docs[i])
            norm = 1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 1.0)
            s = 0.0
            for t, q in qtf.items():
                f = tf.get(t, 0)
                if f == 0:
                    continue
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * norm)
            scores.append(s)
        return scores

    def _examples_text(self, input: str, budget: int) -> str:
        if not self.examples:
            return ""
        scores = self._scores(input)
        order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
        rng = sorted(order, key=lambda i: _stable_seed(self.examples[i]["input"] + input) % 1000003)
        chosen: list[int] = []
        seen: set[int] = set()
        used = 0

        def part(i):
            e = self.examples[i]
            return f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}"

        # top-k by score
        for i in order[: self.k]:
            p = part(i)
            if used + len(p) + 2 <= budget:
                chosen.append(i)
                seen.add(i)
                used += len(p) + 2
        labels_present = {self.examples[i]["target"] for i in chosen}
        # backfill: unseen labels first
        for i in rng:
            if i in seen:
                continue
            p = part(i)
            if used + len(p) + 2 > budget:
                continue
            if self.examples[i]["target"] not in labels_present:
                chosen.append(i)
                seen.add(i)
                labels_present.add(self.examples[i]["target"])
                used += len(p) + 2
        for i in rng:
            if i in seen:
                continue
            p = part(i)
            if used + len(p) + 2 > budget:
                continue
            chosen.append(i)
            seen.add(i)
            used += len(p) + 2
        final_order = sorted(chosen, key=lambda i: _stable_seed(self.examples[i]["input"] + input))
        return "\n\n".join(part(i) for i in final_order)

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
        self._indexed = False

    def get_context_length(self) -> int:
        return len(self._examples_text("probe", MAX_CHARS - 800)) if self.examples else 0

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._indexed = False
