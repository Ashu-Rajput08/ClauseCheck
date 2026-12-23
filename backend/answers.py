"""Short-lived reuse of exact policy lookups inside the single workflow lock."""
from collections import OrderedDict
from hashlib import sha256
from time import monotonic

from agents import citations_for
from validation import verified_sources


class PolicyAnswers:
    def __init__(self):
        self.entries = OrderedDict()

    def lookup(self, workflow, owner, question):
        key = owner, sha256(question.encode()).digest()
        cached = self.entries.get(key)
        if cached:
            expires, result = cached
            if expires > monotonic():
                manual = workflow.retriever.clauses
                sources = [manual.get(c.clause) for c in result.citations]
                if all(sources) and verified_sources(sources) and citations_for(sources) == result.citations:
                    return result.model_copy(deep=True)
            del self.entries[key]
        state = workflow.run(question)
        result = state["result"]
        if (result.decision == "ANSWER" and result.citations
                and getattr(state.get("plan"), "operation", None) == "policy"):
            self.entries[key] = monotonic() + 600, result.model_copy(deep=True)
            if len(self.entries) > 128:
                self.entries.popitem(last=False)
        return result
