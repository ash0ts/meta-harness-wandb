"""Label-signature memory with discriminative keyword hints.

Learns, for each label, the terms most distinctive of that label relative to
all others (log-odds style salience with stopword pruning). At prediction
time it injects a label-to-signature hint table plus retrieval-ranked
examples, backfilling the character budget with examples from labels not
yet represented in the prompt.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD_RE = re.compile(r"[\w]{2,}")
_STOP = set("the a an and or of to in on for with is are was were be been this that it its as at by from".split())


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class LabelSignatureMemory(MemorySystem):
    """Distinctive-label keyword signatures + inverted-index retrieval."""

    def __init__(self, llm: LLMCallable, top_k_words: int = 8) -> None:
        super().__init__(llm)
        self.top_k_words = top_k_words
        self.examples: list[dict[str, str]] = []
        self._signatures: dict[str, list[str]] = {}
        self._doc_counts: list[Counter] = []
        self._labels: list[str] = []
        self._df: Counter = Counter()

    def _index(self) -> None:
        self._doc_counts = [Counter(_words(e.get("raw_question", e["input"]))) for e in self.examples]
        self._labels = [e["target"] for e in self.examples]
        self._df = Counter()
        for c in self._doc_counts:
            self._df.update(c.keys())
        by_label: dict[str, Counter] = defaultdict(Counter)
        for c, lab in zip(self._doc_counts, self._labels):
            by_label[lab].update(c)
        n = max(len(self.examples), 1)
        self._signatures = {}
        for lab, cnt in by_label.items():
            nl = sum(cnt.values())
            scored = []
            for w, f in cnt.items():
                if w in _STOP:
                    continue
                bg = (self._df[w] - f) / max(n - nl, 1)
                fg = f / max(nl, 1)
                if fg <= bg:
                    continue
                scored.append((math.log(fg / max(bg, 1e-9)) * min(f, 5), w))
            scored.sort(reverse=True)
            self._signatures[lab] = [w for _, w in scored[:self.top_k_words]]

    def _score(self, qw: Counter) -> list[float]:
        scores = []
        for c in self._doc_counts:
            s = 0.0
            for w in qw:
                if w in c:
                    s += math.log(1.0 + c[w]) / math.log(1.0 + self._df[w])
            scores.append(s)
        return scores

    def _hint_table(self) -> str:
        lines = ["Answer key (each answer with its most characteristic terms):"]
        for lab, sig in sorted(self._signatures.items()):
            lines.append(f"- {lab}: {', '.join(sig)}")
        return "\n".join(lines)

    def _format(self, chosen: list[int], header: str) -> str:
        parts, total = [], len(header)
        for i in chosen:
            ex = self.examples[i]
            q = ex.get("raw_question", ex["input"])
            part = f"Q: {q}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return (header + "\n\n" if header else "") + "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if self.examples:
            if not self._doc_counts:
                self._index()
            qw = Counter(_words(input))
            scores = self._score(qw)
            order = sorted(range(len(self.examples)), key=lambda i: -scores[i])
            top = order[:20]
            seen = {self._labels[i] for i in top}
            chosen = list(top)
            for i in order[20:]:
                if self._labels[i] not in seen:
                    seen.add(self._labels[i])
                    chosen.append(i)
            for i in order[20:]:
                if i not in chosen:
                    chosen.append(i)
            examples_section = self._format(chosen, self._hint_table())
        else:
            examples_section = ""
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"full_response": response}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return len(self._format(list(range(len(self.examples))), self._hint_table()))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._doc_counts = []
        self._index()
