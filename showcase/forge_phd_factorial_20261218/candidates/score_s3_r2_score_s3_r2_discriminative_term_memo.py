"""Discriminative Term Memory.

Learns, from training data, which terms are most discriminative for each label
(pointwise mutual information between term occurrence and label). At predict
time, highlights the query's most informative terms and their associated labels,
alongside a small set of balanced demonstrations covering all labels.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_TERMS_PER_LABEL = 8
DEMO_PER_LABEL = 3

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Pay attention to the discriminative terms and their associated labels
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class DiscriminativeTermMemory(MemorySystem):
    """Inject label-associated discriminative terms plus balanced demos."""

    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.term_label_pmi: dict[str, dict[str, float]] = {}

    def _learn_pmi(self) -> None:
        n = len(self.examples)
        self.term_label_pmi = {}
        if n == 0:
            return
        label_counts: Counter = Counter(e["target"] for e in self.examples)
        joint: dict[str, Counter] = defaultdict(Counter)
        term_counts: Counter = Counter()
        for e in self.examples:
            for t in set(_tokens(e["input"])):
                term_counts[t] += 1
                joint[t][e["target"]] += 1
        for term, lc in joint.items():
            tc = term_counts[term]
            if tc < 2:
                continue
            scores: dict[str, float] = {}
            for label, c in lc.items():
                p_xy = c / n
                p_x = tc / n
                p_y = label_counts[label] / n
                if p_xy > 0 and p_x > 0 and p_y > 0:
                    scores[label] = math.log(p_xy / (p_x * p_y))
            if scores:
                self.term_label_pmi[term] = scores

    def _hints(self, query: str) -> str:
        q_terms = set(_tokens(query))
        best: dict[str, tuple[float, str]] = {}
        for term in q_terms:
            for label, score in self.term_label_pmi.get(term, {}).items():
                if label not in best or score > best[label][0]:
                    best[label] = (score, term)
        if not best:
            return ""
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:MAX_TERMS_PER_LABEL]
        lines = [
            f"- term '{term}' is strongly associated with answer '{label}'"
            for label, (score, term) in ranked
        ]
        return "**Discriminative term hints (from training data statistics):**\n" + "\n".join(lines)

    def _balanced_demos(self) -> str:
        by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        for e in self.examples:
            by_label[e["target"]].append(e)
        parts: list[str] = []
        total = 0
        for label in sorted(by_label):
            for e in by_label[label][-DEMO_PER_LABEL:]:
                question = e.get("raw_question", e["input"])
                part = f"Q: {question}\nA: {e['target']}"
                if total + len(part) > MAX_CHARS - 1500:
                    return "\n\n".join(parts)
                parts.append(part)
                total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        sections = [s for s in (self._balanced_demos(), self._hints(input)) if s]
        prompt = PROMPT_TEMPLATE.format(
            examples_section="\n\n".join(sections), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(self.examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._learn_pmi()

    def get_context_length(self) -> int:
        sections = [s for s in (self._balanced_demos(),) if s]
        return len("\n\n".join(sections))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._learn_pmi()
