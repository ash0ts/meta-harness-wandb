"""Retrieval memory: select the most similar stored examples per query.

Uses token-set Jaccard similarity (stdlib only) between the query and each
stored example to pick the top-k most relevant demonstrations, rather than
injecting all examples. Keeps context compact and query-focused.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _tokens(text: str) -> set:
    return set(_TOKEN_RE.findall(text.lower()))


def _sim(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class KnntokenRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, top_k: int = 12) -> None:
        super().__init__(llm)
        self.top_k = top_k
        self.examples: list[dict[str, Any]] = []
        self._toks: list[set] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            ex = {"q": q, "a": r["ground_truth"]}
            self.examples.append(ex)
            self._toks.append(_tokens(r["input"] + " " + q))

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        qtok = _tokens(input)
        scored = [
            (_sim(qtok, t), i) for i, t in enumerate(self._toks)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.examples[i] for _, i in scored[: self.top_k]]

    def _format(self, examples: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for ex in examples:
            part = f"Q: {ex['q']}\nA: {ex['a']}"
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._select(input)
        prompt = (
            "Solve the problem below based on the most relevant examples.\n\n"
            f"{self._format(examples)}\n\n"
            f"**Problem:**\n{input}\n\n"
            "Follow the patterns shown in the examples above.\n"
            'Respond in JSON format:\n'
            '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}'
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_used": len(examples)}

    def get_context_length(self) -> int:
        return len(self._format(self.examples[: self.top_k]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._toks = [_tokens(e["q"]) for e in self.examples]
