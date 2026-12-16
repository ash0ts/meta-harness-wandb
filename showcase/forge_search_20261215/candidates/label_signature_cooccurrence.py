"""Label co-occurrence prior + per-label keyword signature memory.

Learns, per distinct label token, the input tokens most discriminative for
that label (high pointwise lift). At predict time, retrieves nearest examples
and injects a compact "label signature" hint listing the strongest cue tokens
for each candidate label, improving recall of secondary labels in multi-label
settings.
"""

from json import dumps, loads
from re import compile as _compile
from collections import Counter, defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
_WORD = _compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _labels(target: str) -> list[str]:
    return sorted(set(_tok(str(target))))


PROMPT = """Solve the problem below based on the examples provided.

{examples}

**Label cue hints (tokens strongly associated with each label in the examples):**
{hints}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- If multiple labels apply, include all of them
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


class LabelSignatureCooccurrence(MemorySystem):
    def __init__(self, llm: LLMCallable, max_examples: int = 30):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples: list[dict[str, str]] = []
        self.signatures: dict[str, list[str]] = {}
        self.cooc: dict[str, dict[str, int]] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        tot: Counter = Counter()
        pos: dict[str, Counter] = {}
        lab_counts: Counter = Counter()
        lab_sets = []
        for ex in self.examples:
            ts = set(_tok(ex.get("raw_question", ex["input"])))
            ls = _labels(ex["target"])
            lab_sets.append(ls)
            tot.update(ts)
            for l in ls:
                lab_counts[l] += 1
                if l not in pos:
                    pos[l] = Counter()
                pos[l].update(ts)
        n = max(1, len(self.examples))
        self.signatures = {}
        for l, cnt in pos.items():
            nl = max(1, lab_counts[l])
            scored = []
            for t, c in cnt.items():
                lift = (c / nl) / ((tot[t] + 1) / (n + 1))
                if c >= 2:
                    scored.append((lift, t))
            scored.sort(key=lambda x: (-x[0], x[1]))
            self.signatures[l] = [t for _, t in scored[:8]]
        co: dict[str, Counter] = {}
        for ls in lab_sets:
            for a in ls:
                if a not in co:
                    co[a] = Counter()
                for b in ls:
                    if a != b:
                        co[a][b] += 1
        self.cooc = {a: dict(b) for a, b in co.items()}

    def _candidates(self, input: str) -> list[str]:
        ts = set(_tok(input))
        scored = []
        for l, sig in self.signatures.items():
            s = sum(1 for t in sig if t in ts)
            if s > 0:
                scored.append((s, l))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [l for _, l in scored[:10]]

    def _hints(self, cands: list[str]) -> str:
        return "\n".join(
            f"- {l}: cues = {', '.join(self.signatures.get(l, []))}" for l in cands
        )

    def _examples_section(self, input: str) -> str:
        if not self.examples:
            return ""
        ts = set(_tok(input))
        scored = []
        for i, ex in enumerate(self.examples):
            ets = set(_tok(ex.get("raw_question", ex["input"])))
            scored.append((len(ts & ets) / (len(ets) + 1), i, ex))
        scored.sort(key=lambda x: (-x[0], x[1]))
        parts, total = [], 0
        for _, _, ex in scored[: self.max_examples]:
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS - 4000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        cands = self._candidates(input)
        prompt = PROMPT.format(
            examples=self._examples_section(input),
            hints=self._hints(cands),
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "candidates": cands}

    def get_context_length(self) -> int:
        return len(self._examples_section(""))

    def get_state(self) -> str:
        return dumps(
            {"examples": self.examples, "signatures": self.signatures, "cooc": self.cooc}
        )

    def set_state(self, state: str) -> None:
        data = loads(state)
        self.examples = data.get("examples", [])
        self.signatures = data.get("signatures", {})
        self.cooc = data.get("cooc", {})
