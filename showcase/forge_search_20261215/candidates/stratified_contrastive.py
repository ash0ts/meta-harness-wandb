"""Label-stratified diverse retrieval with contrastive hard neighbors.

Groups examples by target label, retrieves the nearest neighbor per distinct
label (diversity across the label space), and appends contrastive pairs of
near-identical inputs with different labels to sharpen decision boundaries.
"""

from json import dumps
from json import loads
from re import findall

from ..llm import LLMCallable
from ..memory_system import MemorySystem
from ..memory_system import extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Note the contrastive pairs: very similar questions can have different answers
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text):
    return findall(r"[a-z0-9]+", text.lower())


def _jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class StratifiedContrastiveMemory(MemorySystem):
    """Per-label nearest examples + contrastive hard-neighbor pairs."""

    def __init__(self, llm, per_label=2, max_pairs=8):
        super().__init__(llm)
        self.per_label = per_label
        self.max_pairs = max_pairs
        self.examples = []

    def learn_from_batch(self, batch_results):
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            self.examples.append({
                "q": q, "target": r["ground_truth"],
                "tokens": _tokenize(q),
            })

    def _select(self, input):
        if not self.examples:
            return []
        qt = _tokenize(input)
        by_label = {}
        for e in self.examples:
            by_label.setdefault(e["target"], []).append(e)
        # nearest examples per label (label-stratified diversity)
        picked = []
        for label, group in by_label.items():
            ranked = sorted(group,
                            key=lambda e: _jaccard(qt, e["tokens"]),
                            reverse=True)
            picked.extend(ranked[: self.per_label])
        # contrastive pairs: two near-identical inputs, different labels
        pairs = []
        for i, a in enumerate(self.examples):
            best_j, best_b = 0.0, None
            for b in self.examples:
                if b["target"] == a["target"]:
                    continue
                j = _jaccard(a["tokens"], b["tokens"])
                if j > best_j:
                    best_j, best_b = j, b
            if best_b is not None and best_j > 0.3:
                pairs.append((best_j, a, best_b))
        pairs.sort(key=lambda p: p[0], reverse=True)
        seen, out = set(), []
        for j, a, b in pairs[: self.max_pairs]:
            for e in (a, b):
                key = (e["q"], e["target"])
                if key not in seen:
                    seen.add(key)
                    out.append(e)
        return picked, out

    def _format(self, input):
        if not self.examples:
            return ""
        picked, contrast = self._select(input)
        parts, total = [], 0

        def add(e):
            nonlocal total
            part = "Q: %s\nA: %s" % (e["q"], e["target"])
            if total + len(part) > MAX_CHARS - 3000:
                return False
            parts.append(part)
            total += len(part) + 2
            return True

        for e in picked:
            if not add(e):
                break
        if contrast:
            parts.append("**Contrastive pairs (similar questions, different answers):**")
            for e in contrast:
                if not add(e):
                    break
        return "\n\n".join(parts)

    def predict(self, input):
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response,
                        "num_examples": len(self.examples)}

    def get_context_length(self):
        return len(self._format(""))

    def get_state(self):
        slim = [{"q": e["q"], "target": e["target"]} for e in self.examples]
        return dumps({"examples": slim})

    def set_state(self, state):
        data = loads(state)
        self.examples = [
            {"q": e["q"], "target": e["target"], "tokens": _tokenize(e["q"])}
            for e in data.get("examples", [])
        ]
