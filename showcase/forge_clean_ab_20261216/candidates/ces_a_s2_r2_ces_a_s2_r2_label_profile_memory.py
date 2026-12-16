"""Label-profile memory.

Learns per-label keyword profiles (distinctive terms) from training data.
At predict time, ranks labels by profile overlap with the input and shows
representative examples for the most relevant labels first, plus a label
list so the model knows the candidate answer space.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TOP_LABELS = 6
PER_LABEL = 3
MAX_KEYWORDS = 60

PROMPT = """Solve the problem below. The most relevant answer classes and example pairs are given.

**Known answer classes:** {label_list}

{examples}

**Problem:**
{input}

**Instructions:**
- Choose the answer following the example patterns; match answer format exactly
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class LabelProfileMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.ex_by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.profiles: dict[str, Counter] = {}
        self._df: Counter = Counter()

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.ex_by_label[r["ground_truth"]].append({"q": q, "t": r["ground_truth"]})
        # rebuild profiles
        self.profiles = {}
        self._df = Counter()
        tf: dict[str, Counter] = {}
        for lab, exs in self.ex_by_label.items():
            c = Counter()
            for e in exs:
                c.update(set(_words(e["q"])))
            tf[lab] = c
            for w in c:
                self._df[w] += 1
        nlab = max(1, len(self.ex_by_label))
        for lab, c in tf.items():
            self.profiles[lab] = Counter(
                {
                    w: cnt * math.log((nlab + 1) / (self._df.get(w, 0) + 1))
                    for w, cnt in c.items()
                }
            )

    def _rank_labels(self, input: str) -> list[str]:
        qw = set(_words(input))
        scored = []
        for lab, prof in self.profiles.items():
            top = dict(prof.most_common(MAX_KEYWORDS))
            score = sum(top.get(w, 0.0) for w in qw)
            scored.append((score, lab))
        scored.sort(key=lambda p: (-p[0], p[1]))
        return [lab for _, lab in scored]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self.ex_by_label:
            prompt = PROMPT.format(label_list="", examples="", input=input)
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": 0}
        labels = self._rank_labels(input)[:TOP_LABELS]
        label_list = " | ".join(labels)
        parts, total = [], 0
        for lab in labels:
            for e in self.ex_by_label[lab][:PER_LABEL]:
                part = f"Q: {e['q']}\nA: {e['t']}"
                if total + len(part) > MAX_CHARS - 500:
                    break
                parts.append(part)
                total += len(part) + 2
        prompt = PROMPT.format(label_list=label_list, examples="\n\n".join(parts), input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": sum(len(v) for v in self.ex_by_label.values()),
        }

    def get_context_length(self) -> int:
        if not self.ex_by_label:
            return 0
        labels = self._rank_labels("")[:TOP_LABELS]
        parts = [f"Q: {e['q']}\nA: {e['t']}" for lab in labels for e in self.ex_by_label[lab][:PER_LABEL]]
        return len("\n\n".join(parts)) + len(" | ".join(labels))

    def get_state(self) -> str:
        return json.dumps({"ex_by_label": dict(self.ex_by_label)})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.ex_by_label = defaultdict(list, data.get("ex_by_label", {}))
        self.learn_from_batch([])  # rebuild profiles from restored examples
