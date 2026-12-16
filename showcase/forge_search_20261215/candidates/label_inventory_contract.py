"""Label-inventory header + format contract memory.

Builds a compact observed label inventory from training data and injects it as
a header with explicit format rules (delimiter style inferred from observed
targets), constraining the model to the observed output space and format.
"""

from collections import Counter
from json import dumps
from json import loads

from ..llm import LLMCallable
from ..memory_system import MemorySystem
from ..memory_system import extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{header_section}

**Examples:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _split_label(target):
    """Split a target into label tokens using common delimiters."""
    for sep in ("; ", ";", ", ", ",", "|", " / ", "/"):
        if sep in target:
            return [p.strip() for p in target.split(sep) if p.strip()]
    return [target.strip()]


class LabelInventoryMemory(MemorySystem):
    """Injects observed label inventory + format rules as a prompt header."""

    def __init__(self, llm, max_examples=40):
        super().__init__(llm)
        self.max_examples = max_examples
        self.examples = []
        self.label_counts = Counter()
        self.delim = ", "

    def learn_from_batch(self, batch_results):
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            t = r["ground_truth"]
            self.examples.append({"q": q, "target": t})
            for lab in _split_label(t):
                self.label_counts[lab] += 1
        # infer dominant delimiter from observed targets
        for sep in ("; ", ";", ", ", "|", "/"):
            hits = sum(1 for e in self.examples if sep in e["target"])
            if hits > len(self.examples) // 4:
                self.delim = sep
                break

    def _header(self):
        if not self.label_counts:
            return ""
        labels = [l for l, _ in self.label_counts.most_common(60)]
        inv = self.delim.join(labels)
        if len(inv) > 3000:
            inv = inv[:3000]
        return (
            "**Observed answer space (use ONLY these answer tokens):**\n"
            + inv
            + "\n\n**Format rules:**\n"
            + "- If the answer is a single item, output exactly one item from the list above.\n"
            + "- If multiple items apply, output them separated by '"
            + self.delim.strip() + "', matching the examples.\n"
            + "- Never invent answer items outside the observed list."
        )

    def _examples_section(self):
        if not self.examples:
            return ""
        use = self.examples[-self.max_examples:]
        parts, total = [], 0
        for e in use:
            part = "Q: %s\nA: %s" % (e["q"], e["target"])
            if total + len(part) > MAX_CHARS - 4000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input):
        prompt = PROMPT_TEMPLATE.format(
            header_section=self._header(),
            examples_section=self._examples_section(),
            input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        # constrain answer to observed inventory
        if answer is not None and self.label_counts:
            labs = _split_label(answer)
            keep = [l for l in labs if l in self.label_counts]
            if keep:
                answer = self.delim.join(keep)
        return answer, {"full_response": response,
                        "num_labels": len(self.label_counts)}

    def get_context_length(self):
        return len(self._header()) + len(self._examples_section())

    def get_state(self):
        return dumps({"examples": self.examples,
                      "label_counts": dict(self.label_counts),
                      "delim": self.delim})

    def set_state(self, state):
        data = loads(state)
        self.examples = data.get("examples", [])
        self.label_counts = Counter(data.get("label_counts", {}))
        self.delim = data.get("delim", ", ")
