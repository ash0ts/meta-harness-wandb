"""Cluster-centroid kNN memory: group training examples by label and token
overlap, store compact cluster representatives, retrieve nearest clusters
and their exemplars for the query.
"""

import json
import re
from collections import defaultdict
from typing import Any

from text_classification.llm import LLMCallable
from text_classification.memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_CLUSTERS = 40
PER_CLUSTER = 2
TOP_CLUSTERS = 6

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower()))


def _jaccard(a: Any, b: Any) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class ClusterCentroidKNNMemory(MemorySystem):
    def __init__(self, llm: LLMCallable) -> None:
        super().__init__(llm)
        self.clusters: list[dict[str, Any]] = []
        self._pending: list[dict[str, Any]] = []

    def _build_clusters(self) -> None:
        examples = self._pending
        self._pending = []
        if not examples:
            return
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in examples:
            by_label[ex["target"]].append(ex)
        seeds: list[list[dict[str, Any]]] = []
        for group in by_label.values():
            subgroups: list[list[dict[str, Any]]] = [[group[0]]]
            for ex in group[1:]:
                best, best_sim = None, -1.0
                for gi, sg in enumerate(subgroups):
                    sim = max(_jaccard(ex["tokens"], m["tokens"]) for m in sg)
                    if sim > best_sim:
                        best_sim, best = sim, gi
                if best is not None and best_sim >= 0.25 and len(subgroups) < 6:
                    subgroups[best].append(ex)
                else:
                    subgroups.append([ex])
            seeds.extend(subgroups)
        seeds.sort(key=len, reverse=True)
        for sg in seeds[:MAX_CLUSTERS]:
            sg_sorted = sorted(sg, key=lambda e: -len(e["tokens"]))
            self.clusters.append(
                {"label": sg[0]["target"], "members": sg_sorted[: PER_CLUSTER + 3]}
            )

    def _retrieve(self, input: str) -> list[dict[str, Any]]:
        if not self.clusters:
            return []
        q = _tokens(input)
        scored = []
        for i, cl in enumerate(self.clusters):
            sim = max((_jaccard(q, m["tokens"]) for m in cl["members"]), default=0.0)
            scored.append((sim, -len(cl["members"]), i))
        scored.sort(reverse=True)
        out: list[dict[str, Any]] = []
        for _, _, i in scored[:TOP_CLUSTERS]:
            out.extend(self.clusters[i]["members"][:PER_CLUSTER])
        return out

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
        examples = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(examples), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_examples": len(examples)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self._pending.append(
                {"question": q, "target": r["ground_truth"], "tokens": sorted(_tokens(q))}
            )
        self._build_clusters()

    def get_context_length(self) -> int:
        if not self.clusters or not self.clusters[0]["members"]:
            return 0
        ex = self.clusters[0]["members"][0]
        return len(self._format(self._retrieve(ex["question"])))

    def get_state(self) -> str:
        return json.dumps({"clusters": self.clusters})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.clusters = data.get("clusters", [])
