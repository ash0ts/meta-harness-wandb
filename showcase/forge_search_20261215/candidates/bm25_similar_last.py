"""BM25 similarity retrieval memory.

Indexes training examples with a BM25 lexical scorer (stdlib only). At predict
time, retrieves the most similar examples and orders them most-similar-LAST
(recency bias) so the nearest analogues sit closest to the query.
"""

from json import dumps
from json import loads
from math import log
from re import findall

from ..llm import LLMCallable
from ..memory_system import MemorySystem
from ..memory_system import extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the similar examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _tokenize(text):
    return findall(r"[a-z0-9]+", text.lower())


class BM25RetrievalMemory(MemorySystem):
    """BM25 retrieval over stored examples, most-similar-last ordering."""

    def __init__(self, llm, k1=1.5, b=0.75, top_k=30):
        super().__init__(llm)
        self.k1 = k1
        self.b = b
        self.top_k = top_k
        self.docs = []
        self.avgdl = 1.0
        self.df = {}

    def _rebuild_stats(self):
        self.df = {}
        for d in self.docs:
            for t in set(d["tokens"]):
                self.df[t] = self.df.get(t, 0) + 1
        lens = [len(d["tokens"]) for d in self.docs] or [1]
        self.avgdl = sum(lens) / len(lens)

    def _score(self, qtokens, doc):
        n = len(self.docs)
        s = 0.0
        tf = doc["tf"]
        dl = len(doc["tokens"])
        for t in qtokens:
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = log(1 + (n - self.df.get(t, 0) + 0.5) /
                      (self.df.get(t, 0) + 0.5))
            s += idf * f * (self.k1 + 1) / (f + self.k1 *
                        (1 - self.b + self.b * dl / self.avgdl))
        return s

    def learn_from_batch(self, batch_results):
        for r in batch_results:
            q = r.get("raw_question", r["input"])
            toks = _tokenize(q)
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.docs.append({
                "q": q, "target": r["ground_truth"], "tokens": toks, "tf": tf,
            })
        self._rebuild_stats()

    def _format_examples(self, input):
        if not self.docs:
            return ""
        qt = _tokenize(input)
        scored = sorted(((self._score(qt, d), i, d)
                         for i, d in enumerate(self.docs)), reverse=True)
        picked = [d for _, _, d in scored[: self.top_k]]
        # most similar last (recency bias)
        picked.reverse()
        parts, total = [], 0
        for d in picked:
            part = "Q: %s\nA: %s" % (d["q"], d["target"])
            if total + len(part) > MAX_CHARS - 2000:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input):
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format_examples(input), input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "num_docs": len(self.docs)}

    def get_context_length(self):
        return len(self._format_examples(""))

    def get_state(self):
        slim = [{"q": d["q"], "target": d["target"]} for d in self.docs]
        return dumps({"docs": slim})

    def set_state(self, state):
        data = loads(state)
        self.docs = []
        for e in data.get("docs", []):
            toks = _tokenize(e["q"])
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.docs.append({"q": e["q"], "target": e["target"],
                              "tokens": toks, "tf": tf})
        self._rebuild_stats()
