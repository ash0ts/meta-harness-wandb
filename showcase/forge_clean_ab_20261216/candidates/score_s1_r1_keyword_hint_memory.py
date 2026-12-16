"""Keyword-Hint Memory.

Learns, per answer value, which words are statistically over-represented in
training inputs carrying that answer (a multinomial-Naive-Bayes keyword
signature). At prediction time it scores candidate answers against the
current input, injects the most discriminative keyword evidence into the
prompt, and shows the best-matching stored example per answer as a
demonstration.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 28000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

{hints_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD_RE = re.compile(r"[a-z0-9]+")


class KeywordHintMemory(MemorySystem):
    """Naive-Bayes keyword signatures per answer, used as prompt hints."""

    def __init__(self, llm: LLMCallable, top_words: int = 8) -> None:
        super().__init__(llm)
        self.top_words = top_words
        self.examples: list = []
        self.answers: list = []
        self.word_counts: dict = defaultdict(Counter)
        self.total_counts: Counter = Counter()
        self.doc_counts: Counter = Counter()
        self.answer_counts: Counter = Counter()

    @staticmethod
    def _text(ex: dict) -> str:
        return ex.get("raw_question", ex["input"])

    def _tokens(self, text: str) -> list:
        return _WORD_RE.findall(text.lower())

    def _score_answer(self, answer: str, toks: list) -> float:
        total = self.answer_counts[answer]
        if total == 0:
            return -1e9
        score = math.log(total)
        vocab = max(1, len(self.total_counts))
        denom = self.doc_counts[answer] + vocab
        for t in toks:
            score += math.log((self.word_counts[answer][t] + 1) / denom)
        return score

    def _hints(self, toks: list) -> list:
        hints = []
        for answer in self.answers:
            words = []
            for t in self.word_counts[answer].most_common(self.top_words * 2):
                if t[0] in toks and t[0] not in [w[0] for w in words]:
                    words.append(t)
                if len(words) >= 3:
                    break
            if words:
                hints.append((answer, [w[0] for w in words]))
        return hints

    def _format_examples(self, examples: list) -> str:
        parts = []
        total = 0
        for ex in examples:
            part = "Q: " + self._text(ex) + "\nA: " + str(ex["target"])
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple:
        toks = self._tokens(input)
        if self.answers:
            ranked = sorted(
                ((self._score_answer(a, toks), a) for a in self.answers),
                key=lambda t: -t[0],
            )
            hint_answers = [a for _, a in ranked[:5]]
        else:
            hint_answers = []
        hints = self._hints(toks)
        hints_section = ""
        if hints:
            lines = [
                f"- {ans}: indicative words {', '.join(ws)}"
                for ans, ws in hints
                if ans in hint_answers
            ]
            if lines:
                hints_section = (
                    "**Statistical word associations observed in training:**\n"
                    + "\n".join(lines)
                )
        by_answer = defaultdict(list)
        for ex in self.examples:
            by_answer[str(ex["target"])].append(ex)
        demos = []
        for a in hint_answers:
            if a in by_answer:
                demos.append(by_answer[a][0])
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(demos),
            hints_section=hints_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_answers": len(self.answers),
            "hint_answers": hint_answers,
        }

    def learn_from_batch(self, batch_results: list) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            answer = str(r["ground_truth"])
            if answer not in self.answers:
                self.answers.append(answer)
            self.answer_counts[answer] += 1
            toks = self._tokens(self._text(ex))
            self.doc_counts[answer] += len(toks) + 1
            for t in toks:
                self.word_counts[answer][t] += 1
                self.total_counts[t] += 1

    def get_context_length(self) -> int:
        return len(hints_stub) if False else 0

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "answers": self.answers,
                "word_counts": {a: c for a, c in self.word_counts.items()},
                "total_counts": dict(self.total_counts),
                "doc_counts": dict(self.doc_counts),
                "answer_counts": dict(self.answer_counts),
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.answers = data.get("answers", [])
        self.word_counts = defaultdict(
            Counter, {a: Counter(c) for a, c in data.get("word_counts", {}).items()}
        )
        self.total_counts = Counter(data.get("total_counts", {}))
        self.doc_counts = Counter(data.get("doc_counts", {}))
        self.answer_counts = Counter(data.get("answer_counts", {}))
