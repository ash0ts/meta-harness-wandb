"""TF-IDF Lexical Retrieval Memory.

Learns per-example token statistics during training (stdlib only) and at
prediction time retrieves the training examples most lexically similar to
the test input, then backfills the remaining character budget with
examples prioritizing labels not yet represented.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
STOP = set("a an the of to in on for and or is are be was were it its with as at by from this that".split())
PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

Respond in JSON format.

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


class TfidfRetrievalMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({"q": q, "t": str(r["ground_truth"]),
                                 "tf": Counter(_tokens(q))})
        df: Counter = Counter()
        for ex in self.examples:
            df.update(ex["tf"].keys())
        n = max(1, len(self.examples))
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}

    def _similarity(self, ex: dict[str, Any], qtf: Counter) -> float:
        idf = self.idf
        num = sum(c * idf.get(w, 1.0) for w, c in ex["tf"].items() if w in qtf)
        den = math.sqrt(sum((c * idf.get(w, 1.0)) ** 2 for w, c in ex["tf"].items()))
        return num / den if den else 0.0

    def _format(self, chosen: list[dict[str, Any]], reserve: int) -> str:
        parts: list[str] = []
        total = 0
        for ex in chosen:
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if total + len(part) + 2 + reserve > MAX_CHARS:
                continue
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(examples_section="(no examples yet)", input=input)
            response = self.call_llm(prompt)
            return extract_json_field(response, "final_answer"), {"n": 0}
        qtf = Counter(_tokens(input))
        ranked = sorted(self.examples, key=lambda e: -self._similarity(e, qtf))
        chosen: list[dict[str, Any]] = []
        budget = MAX_CHARS - len(input) - 400
        seen_labels: set[str] = set()
        # ranked retrieval phase
        for ex in ranked:
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if sum(len(p) + 2 for p in chosen) + len(part) + 2 > budget:
                continue
            chosen.append(part)
            seen_labels.add(ex["t"])
            if len(chosen) >= 40:
                break
        used = sum(len(p) + 2 for p in chosen)
        # backfill: prioritize labels not yet represented
        remaining = [e for e in ranked if e["t"] not in seen_labels]
        remaining += [e for e in ranked if e["t"] in seen_labels]
        for ex in remaining:
            part = f"Q: {ex['q']}\nA: {ex['t']}"
            if used + len(part) + 2 > budget:
                continue
            chosen.append(part)
            used += len(part) + 2
        section = "\n\n".join(chosen)
        prompt = PROMPT_TEMPLATE.format(examples_section=section, input=input)
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {"n": len(chosen)}

    def get_context_length(self) -> int:
        return len(self._format(self.examples[:20], 400))

    def get_state(self) -> str:
        return json.dumps({"examples": [{"q": e["q"], "t": e["t"]} for e in self.examples]})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = []
        for e in data.get("examples", []):
            self.examples.append({"q": e["q"], "t": e["t"], "tf": Counter(_tokens(e["q"]))})
        self.learn_from_batch([])  # rebuild idf
        df: Counter = Counter()
        for ex in self.examples:
            df.update(ex["tf"].keys())
        n = max(1, len(self.examples))
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
