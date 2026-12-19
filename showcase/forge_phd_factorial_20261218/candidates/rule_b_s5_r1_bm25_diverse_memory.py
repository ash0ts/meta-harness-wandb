"""BM25 Diverse Memory - classic BM25 retrieval over stored examples with
MMR-style redundancy penalty, so selected demonstrations are both relevant
to the query and non-redundant among themselves.

Mechanism: inverted index with IDF weighting built during learning; at
predict time score examples against the query with BM25, then greedily pick
examples maximizing (relevance - redundancy) under the char budget, and
backfill remaining budget with unrepresented-label examples.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 30
LAMBDA = 0.5

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25DiverseMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = TOP_K) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, Any]] = []
        self.doc_tf: list[Counter] = []
        self.df: Counter = Counter()
        self.avg_len = 1.0

    def _bm25(self, query_tokens: list[str], idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        n_docs = max(1, len(self.examples))
        tf = self.doc_tf[idx]
        dl = sum(tf.values())
        score = 0.0
        for qt in query_tokens:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            n_df = self.df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_df + 0.5) / (n_df + 0.5))
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avg_len))
        return score

    def _plen(self, i: int) -> int:
        e = self.examples[i]
        return len(f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}") + 2

    def _redundancy(self, i: int, selected: list[int]) -> float:
        if not selected:
            return 0.0
        ti = self.doc_tf[i]
        denom = sum(ti.values()) or 1
        worst = 0.0
        for j in selected:
            tj = self.doc_tf[j]
            common = sum(min(v, tj.get(t, 0)) for t, v in ti.items())
            worst = max(worst, common / denom)
        return worst

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qtoks = _tokens(input)
        scored = sorted(
            ((self._bm25(qtoks, i), i) for i in range(len(self.examples))),
            reverse=True,
        )[: self.top_k]
        rel = {i: s for s, i in scored}
        max_score = max(rel.values()) or 1.0

        selected: list[int] = []
        used = 0
        pool = [i for _, i in scored if self._plen(i) <= MAX_CHARS]
        while pool and used < MAX_CHARS:
            best_i, best_val = None, -1e18
            for i in pool:
                n = self._plen(i)
                if used + n > MAX_CHARS:
                    continue
                val = rel[i] / max_score - LAMBDA * self._redundancy(i, selected)
                if val > best_val:
                    best_val, best_i = val, i
            if best_i is None:
                break
            selected.append(best_i)
            used += self._plen(best_i)
            pool.remove(best_i)

        # Backfill budget with unrepresented-label examples.
        seen = {self.examples[i]["target"] for i in selected}
        for i in range(len(self.examples)):
            if i in selected:
                continue
            n = self._plen(i)
            if used + n > MAX_CHARS:
                continue
            if self.examples[i]["target"] in seen and used + n > MAX_CHARS * 0.85:
                continue
            selected.append(i)
            used += n
            seen.add(self.examples[i]["target"])
        return [self.examples[i] for i in selected]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        exs = self._select(input)
        section = "\n\n".join(
            f"Q: {e.get('raw_question', e['input'])}\nA: {e['target']}" for e in exs
        )
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_selected": len(exs)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({
                "input": r["input"],
                "raw_question": q,
                "target": r["ground_truth"],
            })
            tf = Counter(_tokens(q))
            self.doc_tf.append(tf)
            for t in tf:
                self.df[t] += 1
        if self.doc_tf:
            self.avg_len = sum(sum(t.values()) for t in self.doc_tf) / len(self.doc_tf)

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        used = 0
        for i in range(len(self.examples)):
            n = self._plen(i)
            if used + n <= MAX_CHARS:
                used += n
        return used

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "df": dict(self.df),
            "avg_len": self.avg_len,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.df = Counter(data.get("df", {}))
        self.avg_len = data.get("avg_len", 1.0)
        self.doc_tf = [
            Counter(_tokens(e.get("raw_question", e["input"]))) for e in self.examples
        ]
