"""Lexical kNN Memory.

Learns a tokenized store of (question, answer) pairs with document
frequencies. At query time, retrieves the stored examples most lexically
similar to the query using an inverted index and idf-weighted overlap
scoring, with a per-answer quota so the retrieved set stays diverse.
No LLM calls during learning; pure standard-library retrieval.
"""

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_Q_CHARS = 400
STOP = set(
    "a an the of to in on for and or is are was were be been this that with "
    "as at by from it its if then than so such not no yes what which who whom "
    "whose how when where why do does did can could should would will shall "
    "may might must".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class LexicalKnnMemory(MemorySystem):
    """Retrieve most lexically similar stored examples per query."""

    def __init__(self, llm: LLMCallable, k: int = 40, per_answer: int = 6) -> None:
        super().__init__(llm)
        self.k = k
        self.per_answer = per_answer
        self.examples: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.doc_freq: dict[str, int] = {}
        self.index: dict[str, set[int]] = {}

    def _add(self, question: str, target: str) -> None:
        idx = len(self.examples)
        self.examples.append({"question": question, "target": target})
        for tok in set(_tokens(question)):
            self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1
            self.index.setdefault(tok, set()).add(idx)

    def _score(self, idx: int, q_tokens: set[str], n_docs: int) -> float:
        ex = self.examples[idx]
        ex_tokens = set(_tokens(ex["question"]))
        if not ex_tokens:
            return 0.0
        overlap = q_tokens & ex_tokens
        if not overlap:
            return 0.0
        weight = sum(
            math.log((n_docs + 1) / (self.doc_freq.get(t, 0) + 1)) for t in overlap
        )
        return weight / math.sqrt(len(ex_tokens))

    def _retrieve(self, query: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q_tokens = set(_tokens(query))
        if not q_tokens:
            return self.examples[: self.k]
        n_docs = len(self.examples)
        candidates: set[int] = set()
        for tok in q_tokens:
            candidates.update(self.index.get(tok, set()))
        scored = sorted(
            ((self._score(i, q_tokens, n_docs), i) for i in candidates),
            key=lambda p: (-p[0], p[1]),
        )
        chosen: list[int] = []
        counts: dict[str, int] = {}
        for _, i in scored:
            target = self.examples[i]["target"]
            if counts.get(target, 0) >= self.per_answer:
                continue
            counts[target] = counts.get(target, 0) + 1
            chosen.append(i)
            if len(chosen) >= self.k:
                break
        return [self.examples[i] for i in chosen]

    def _format_examples(self, query: str) -> str:
        parts: list[str] = []
        total = 0
        for ex in self._retrieve(query):
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = (
            "Solve the problem below based on the most relevant examples.\n\n"
            f"{self._format_examples(input)}\n\n"
            f"**Problem:**\n{input}\n\n"
            "**Instructions:**\n- Follow the patterns in the examples\n"
            "- Respond in JSON format\n\n"
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            raw = r.get("raw_question", r["input"])
            question = re.sub(r"\s+", " ", raw).strip()[:MAX_Q_CHARS]
            target = str(r["ground_truth"])
            key = hashlib.sha256(
                (question.lower() + "\x00" + target.lower()).encode()
            ).hexdigest()
            if key in self.seen:
                continue
            self.seen.add(key)
            self._add(question, target)

    def get_context_length(self) -> int:
        return len(self._format_examples(""))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "seen": sorted(self.seen),
                "doc_freq": self.doc_freq,
                "index": {t: sorted(v) for t, v in self.index.items()},
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.seen = set(data.get("seen", []))
        self.doc_freq = data.get("doc_freq", {})
        self.index = {t: set(v) for t, v in data.get("index", {}).items()}
