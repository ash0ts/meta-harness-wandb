"""Label-prototype memory with explicit label-vocabulary anchoring.

Clusters stored examples by normalized target string, builds a canonical
label vocabulary, and injects (a) the full vocabulary of valid answers and
(b) one representative example per label (chosen by similarity to the query)
into the context, anchoring the model to exact label strings and delimiters.
"""

from json import dumps, loads
from re import compile as _compile
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT = """Solve the problem below.

**Valid answers (choose the answer strictly from this list; copy strings, delimiters and punctuation exactly):**
{vocab}

**Examples (one per answer type, most relevant last):**
{examples}

**Problem:**
{input}

**Instructions:**
- Your final_answer must exactly match one of the valid answers above, including any delimiters.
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


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class LabelPrototypeMemory(MemorySystem):
    """Per-label prototype retrieval with label-vocabulary anchoring."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.labels: list[str] = []
        self.proto: dict[str, dict[str, str]] = {}

    def _rebuild(self) -> None:
        self.labels = []
        self.proto = {}
        for ex in self.examples:
            lab = ex["target"]
            if lab not in self.proto:
                self.proto[lab] = ex
                self.labels.append(lab)

    def _examples_section(self, input: str, budget: int) -> str:
        if not self.examples:
            return ""
        qt = _tokens(input)
        labs = sorted(self.labels, key=lambda l: _jaccard(qt, _tokens(self.proto[l]["input"])))
        parts: list[str] = []
        total = 0
        for lab in labs:
            ex = self.proto[lab]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) + 2 > budget:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _vocab_section(self, input: str, budget: int) -> str:
        if not self.labels:
            return ""
        qt = _tokens(input)
        labs = sorted(self.labels, key=lambda l: -_jaccard(qt, _tokens(self.proto[l]["input"])))
        lines: list[str] = []
        total = 0
        for lab in labs:
            line = f"- {lab}"
            if total + len(line) + 1 > budget:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        vocab = self._vocab_section(input, 5000)
        examples = self._examples_section(input, MAX_CHARS - 1500 - len(vocab))
        prompt = PROMPT.format(vocab=vocab, examples=examples, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_labels": len(self.labels)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild()

    def get_context_length(self) -> int:
        vocab = self._vocab_section("", 5000)
        return len(vocab) + len(self._examples_section("", MAX_CHARS - 1500 - len(vocab)))

    def get_state(self) -> str:
        return dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self._rebuild()
