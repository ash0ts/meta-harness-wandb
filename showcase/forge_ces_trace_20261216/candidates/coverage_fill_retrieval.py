"""Coverage-maximizing retrieval memory.

Two-stage context assembly: (1) the most query-similar examples are placed
closest to the problem; (2) the remaining budget is filled round-robin over
labels not yet shown, maximizing the number of distinct answer types the
model sees within the 30k character budget. Tokenization is a hybrid of
Unicode word/symbol tokens and character bigrams so it works for unspaced
non-ASCII scripts and symbol-dense strings alike.
"""

from json import dumps, loads
from re import compile as _compile
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT = """Solve the problem below using the examples provided.

{examples}

**Problem:**
{input}

**Instructions:**
- Examples closest to the problem (listed last) are most similar to it; other examples show additional answer types.
- Follow the exact answer format of the examples. Copy delimiters and punctuation exactly.
- Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_TOKEN_RE = _compile(r"[a-z0-9]+|[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\sa-z0-9]")


def _tokens(text: str) -> set[str]:
    text = text.lower()
    words = _TOKEN_RE.findall(text)
    out = set(words)
    for w in words:
        if len(w) > 1:
            for i in range(len(w) - 1):
                out.add(w[i : i + 2])
    return out


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CoverageFillMemory(MemorySystem):
    """Similarity-first retrieval with round-robin label coverage fill."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, input: str, budget: int) -> list[dict[str, str]]:
        if not self.examples:
            return []
        qt = _tokens(input)
        scored = sorted(
            self.examples, key=lambda ex: -_sim(qt, _tokens(ex["input"]))
        )
        chosen: list[dict[str, str]] = []
        total = 0
        seen_labels: set[str] = set()

        def _fits(ex: dict[str, str]) -> bool:
            q = ex.get("raw_question", ex["input"])
            return total + len(q) + len(ex["target"]) + 8 <= budget

        for ex in scored:
            if _fits(ex):
                chosen.append(ex)
                seen_labels.add(ex["target"])
                total += len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 8
        # Round-robin fill over labels not yet represented.
        by_label: dict[str, list[dict[str, str]]] = {}
        for ex in self.examples:
            by_label.setdefault(ex["target"], []).append(ex)
        unseen = [labs for lab, labs in by_label.items() if lab not in seen_labels]
        progressed = True
        while progressed and unseen:
            progressed = False
            nxt = []
            for labs in unseen:
                ex = None
                for cand in labs:
                    if _fits(cand):
                        ex = cand
                        labs.remove(cand)
                        break
                if ex is not None:
                    chosen.append(ex)
                    total += len(ex.get("raw_question", ex["input"])) + len(ex["target"]) + 8
                    progressed = True
                if labs:
                    nxt.append(labs)
            unseen = nxt
        return chosen

    def _examples_section(self, input: str, budget: int) -> str:
        parts = []
        for ex in self._select(input, budget):
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        section = self._examples_section(input, MAX_CHARS - 800)
        prompt = PROMPT.format(examples=section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._examples_section("", MAX_CHARS - 800))

    def get_state(self) -> str:
        return dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
