"""Hard-example boosted memory: estimate per-example 'difficulty' from label
frequency and token rarity, over-represent rare/hard training examples in
demonstrations, and retrieve neighbors weighted by that difficulty.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_K = 16

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())


class HardExampleBoostedMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.doc_freq: Counter = Counter()
        self.label_freq: Counter = Counter()

    def _similarity(self, a: list[str], b: list[str]) -> float:
        sa, sb = set(a), set(b)
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / math.sqrt(len(sa) * len(sb))

    def _difficulty(self, ex: dict[str, Any]) -> float:
        # rare labels and rare-token examples are 'hard' -> boost
        label_rarity = 1.0 / math.sqrt(self.label_freq.get(ex["target"], 1))
        if ex["tokens"]:
            idf = sum(
                math.log(1 + len(self.examples) / (1 + self.doc_freq.get(t, 0)))
                for t in set(ex["tokens"])
            ) / len(set(ex["tokens"]))
        else:
            idf = 1.0
        return label_rarity * (0.5 + idf)

    def _select(self, input: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(input)
        scored = []
        for i, ex in enumerate(self.examples):
            sim = self._similarity(q, ex["tokens"])
            score = sim * (1.0 + self._difficulty(ex))
            scored.append((score, sim, i))
        scored.sort(reverse=True)
        picked = []
        seen_labels: Counter = Counter()
        for score, sim, i in scored:
            if len(picked) >= TOP_K:
                break
            ex = self.examples[i]
            # cap per label to preserve diversity among boosted examples
            cap = 4 if seen_labels.total() < 4 else 3
            if seen_labels[ex["target"]] >= cap:
                continue
            picked.append(ex)
            seen_labels[ex["target"]] += 1
        return picked

    def _format(self, examples: list[dict[str, Any]]) -> str:
        parts, total = [], 0
        for ex in examples:
            part = f"Q: {ex['question']}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples = self._select(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(examples), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            toks = _tokens(q)
            for t in set(toks):
                self.doc_freq[t] += 1
            self.label_freq[r["ground_truth"]] += 1
            self.examples.append(
                {"question": q, "target": r["ground_truth"], "tokens": toks}
            )

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        return len(self._format(self._select(self.examples[0]["question"])))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "doc_freq": dict(self.doc_freq),
                "label_freq": dict(self.label_freq),
            }
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.doc_freq = Counter(data.get("doc_freq", {}))
        self.label_freq = Counter(data.get("label_freq", {}))
