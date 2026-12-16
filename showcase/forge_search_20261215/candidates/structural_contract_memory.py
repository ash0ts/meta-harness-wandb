"""Structural length-matching retrieval + output-contract hardening.

Learns the distribution of input lengths and structural features (token count,
digit ratio, delimiter pattern) per example. At predict time, retrieves
demonstrations whose structural profile best matches the query (in addition to
lexical overlap), and injects an explicit output contract: the observed label
vocabulary, the observed answer-format exemplars, and instructions to mirror
the exact answer format. Post-hoc, the raw answer is normalized against the
observed vocabulary to reduce format drift.
"""

from json import dumps, loads
from re import compile as _compile, findall as _findall
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_WORD = _compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _profile(text: str) -> dict[str, float]:
    toks = _tok(text)
    n = max(1, len(text))
    digits = sum(1 for c in text if c.isdigit())
    punct = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return {
        "len": float(len(toks)),
        "digit": digits / n,
        "punct": punct / n,
    }


PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Observed answer vocabulary (use only these tokens where applicable):**
{vocab}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Match the exact answer format shown in the examples (single label, or a set of labels separated the same way)
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class StructuralContractMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 35):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.vocab: list[str] = []
        self.formats: list[str] = []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        vocab = {}
        fmts = {}
        for ex in self.examples:
            for t in _tok(str(ex["target"])):
                vocab[t] = vocab.get(t, 0) + 1
            f = str(ex["target"])
            fmts[f] = fmts.get(f, 0) + 1
        self.vocab = [t for t, _ in sorted(vocab.items(), key=lambda x: -x[1])][:200]
        self.formats = [f for f, _ in sorted(fmts.items(), key=lambda x: -x[1])][:5]

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        qp = _profile(input)
        qts = set(_tok(input))
        scored = []
        for i, ex in enumerate(self.examples):
            text = ex.get("raw_question", ex["input"])
            p = _profile(text)
            d = abs(p["len"] - qp["len"]) / (qp["len"] + 1)
            d += abs(p["digit"] - qp["digit"]) * 5
            d += abs(p["punct"] - qp["punct"]) * 5
            lex = len(qts & set(_tok(text))) / (len(qts) + 1)
            scored.append((lex - 0.5 * d, i, ex))
        scored.sort(key=lambda x: (-x[0], x[1]))
        parts, total = [], 0
        for _, _, ex in scored[: self.max_examples]:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 5000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _vocab_section(self) -> str:
        if not self.vocab:
            return "(none observed yet)"
        return ", ".join(self.vocab)

    def _normalize(self, answer: str) -> str:
        if not answer or not self.vocab:
            return answer
        toks = _tok(answer)
        fixed = [t for t in toks if t in set(self.vocab)]
        if fixed and len(fixed) < len(toks):
            return " ".join(fixed)
        return answer

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = PROMPT.format(
            examples=self._examples_section(input),
            vocab=self._vocab_section(),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = self._normalize(answer)
        return answer, {"full_response": response, "vocab_size": len(self.vocab)}

    def get_context_length(self) -> int:
        return len(self._examples_section("")) + len(self._vocab_section())

    def get_state(self) -> str:
        return dumps(
            {"examples": self.examples, "vocab": self.vocab, "formats": self.formats}
        )

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self.vocab = data.get("vocab", [])
        self.formats = data.get("formats", [])
