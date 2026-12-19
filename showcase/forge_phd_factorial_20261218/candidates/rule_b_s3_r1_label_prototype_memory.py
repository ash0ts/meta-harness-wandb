"""Label-Prototype Memory.

Compresses training examples into per-label character n-gram profiles with
support counts, plus a small set of representative examples per label.
The prompt shows label prototypes (most distinctive common n-grams), label
statistics, and representative examples, backfilling the char budget with
examples from under-represented labels.
"""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
PROMPT_TEMPLATE = """Solve the problem below using the label profiles and examples provided.

{profiles_section}

{examples_section}

**Problem:**
{input}

Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _ngrams(text: str, n: int = 4) -> Counter:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    return Counter(s[i:i + n] for i in range(max(0, len(s) - n + 1)))


class LabelPrototypeMemory(MemorySystem):
    def __init__(self, llm: LLMCallable, per_label_examples: int = 8) -> None:
        super().__init__(llm)
        self.per_label_examples = per_label_examples
        self.examples: list[dict[str, str]] = []
        self.label_counts: Counter = Counter()
        self.profiles: dict[str, list[str]] = {}

    def _rebuild_profiles(self) -> None:
        per_label: dict[str, Counter] = defaultdict(Counter)
        counts: Counter = Counter()
        for ex in self.examples:
            per_label[ex["t"]].update(_ngrams(ex["q"]).keys())
            counts[ex["t"]] += 1
        self.label_counts = counts
        profiles = {}
        for label, grams in per_label.items():
            # distinctive: common in this label
            profiles[label] = [g for g, _ in grams.most_common(15)]
        self.profiles = profiles

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({"q": q, "t": str(r["ground_truth"])})
        self._rebuild_profiles()

    def _profiles_section(self, budget: int) -> str:
        lines = []
        for label, grams in self.profiles.items():
            line = f"Label {label} (n={self.label_counts[label]}): typical fragments: {' '.join(grams)}"
            lines.append(line)
        return "\n".join(lines)[:budget]

    def _examples_section(self, input: str, budget: int) -> str:
        # representative examples: diversity by label, prefer short examples
        by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        for ex in self.examples:
            by_label[ex["t"]].append(ex)
        chosen: list[dict[str, str]] = []
        for label in sorted(by_label, key=lambda l: self.label_counts[l]):
            exs = sorted(by_label[label], key=lambda e: len(e["q"]))
            chosen.extend(exs[: self.per_label_examples])
        # backfill remaining budget with more examples, round-robin labels
        used_any = False
        parts, total = [], 0
        for ex in chosen:
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if total + len(part) + 2 > budget:
                continue
            parts.append(part)
            total += len(part) + 2
            used_any = True
        idx = 0
        pool = [e for e in self.examples if e not in chosen]
        while pool and total < budget:
            ex = pool[idx % len(pool)]
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if total + len(part) + 2 <= budget:
                parts.append(part)
                total += len(part) + 2
            pool.remove(ex)
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        budget = MAX_CHARS - len(input) - 400
        profiles = self._profiles_section(3000) if self.profiles else "(no profiles)"
        examples = self._examples_section(input, budget - len(profiles))
        prompt = PROMPT_TEMPLATE.format(profiles_section=profiles, examples_section=examples, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"n_labels": len(self.profiles)}

    def get_context_length(self) -> int:
        return len(self._profiles_section(3000)) + len(self._examples_section("", 2000))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = [{"q": e["q"], "t": e["t"]} for e in data.get("examples", [])]
        self._rebuild_profiles()
