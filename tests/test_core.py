"""Offline tests: parsing, chunking, prompts and citations, numbers, SFT targets and the agent's self-check.
No model or network is needed (the student is faked)."""
from niyam.parse import Chunk, make_chunks, parse_paragraphs, short_title
from niyam.prompts import REFUSAL, citations, format_passages, is_refusal, numbers
from niyam.sft import cite_sentences

HTML = """<html><body><table><tr><td class="tablecontent2">
<p>RBI/2025-26/12 DOR.No.1</p><p>Dear Sir / Madam,</p>
<p>Chapter I Preliminary</p>
<p>1. Short Title and Commencement</p>
<p>(1) These Directions shall be called the Reserve Bank of India (Test) Directions, 2025.</p>
<p>2. Definitions</p>
<p>(1) In these Directions:</p>
<p>(a) “Bank” means a banking company;</p>
<p>(b) “Complaint” means a representation<sup>3</sup> in writing;</p>
<p>(i) first sub-item;</p>
<p>(ii) second sub-item.</p>
<p>3. Every scheduled bank shall maintain minimum CRR of not less than 99 percent of the required CRR.</p>
<table><tr><td>Rating</td><td>Risk weight (%)</td></tr><tr><td>AAA</td><td>20</td></tr></table>
</td></tr></table></body></html>"""


def test_parse_refs_and_footnotes():
    paras = parse_paragraphs(HTML)
    refs = [p.ref for p in paras]
    assert "cover" in refs[0]
    assert "1(1)" in refs and "2(1)(a)" in refs and "2(1)(b)" in refs
    assert "2(1)(b)(i)" in refs and "2(1)(b)(ii)" in refs
    assert any(p.ref == "3" and "99 percent" in p.text for p in paras)
    assert not any("representation3" in p.text or "representation 3" in p.text for p in paras)   # <sup> dropped
    assert any("AAA | 20" in p.text for p in paras)                                             # data table row
    assert next(p for p in paras if p.ref == "2(1)(a)").heading == "Definitions"


def test_chunks_respect_sections_and_size():
    paras = parse_paragraphs(HTML)
    chunks = make_chunks(paras, dict(id="1", title="Reserve Bank of India (Test) Directions, 2025"), max_chars=120)
    assert all(len(c.text) <= 240 for c in chunks)
    for c in chunks:     # a chunk never spans two top-level sections
        tops = {r.split("(")[0] for r in c.refs}
        assert len(tops) == 1
    assert chunks[-1].cite.startswith("Test")


def test_short_title():
    assert short_title("Reserve Bank of India (Commercial Banks – Know Your Customer) Directions, 2025 "
                       "(Updated as on November 28, 2025)") == "Commercial Banks – Know Your Customer"


def test_citations_and_refusal():
    assert citations("A [1]. B [2, 3]. C [4–5]. bad [9]", 5) == [1, 2, 3, 4, 5]
    assert is_refusal(REFUSAL) and not is_refusal("The limit is 99 percent [1].")
    c = Chunk(id="x:0", doc_id="x", title="Reserve Bank of India (Test) Directions, 2025", department="", date="",
              chapter="", heading="", refs=["3", "3"], text="Text")
    assert format_passages([c]).startswith("[1] (Test, para 3)")


def test_numbers_skip_refs_and_years():
    assert numbers("not less than 99 percent within 30 days, under para 13(1), in 2025") == {"99", "30"}
    assert numbers("₹1,00,000 and 2.5%") == {"100000", "2.5"}


def test_sft_targets_cite_every_sentence():
    out = cite_sentences("Under RBI's KYC directions for banks, updation is every two years. It applies to "
                         "high-risk customers.", 3)
    assert out == "Updation is every two years [3]. It applies to high-risk customers [3]."


class FakeStudent:
    """Replies from a script; the agent's control flow is what is tested."""
    def __init__(self, replies):
        self.replies, self.last = list(replies), {}

    def chat(self, messages, max_tokens=None):
        return self.replies.pop(0)


def test_agent_self_check_retries_unsupported_numbers(monkeypatch):
    import niyam.agent as agent

    chunk = Chunk(id="d:0", doc_id="d", title="Reserve Bank of India (Test) Directions, 2025", department="",
                  date="", chapter="", heading="", refs=["3", "3"],
                  text="Every scheduled bank shall maintain minimum CRR of not less than 99 percent.")

    class FakeRetriever:
        last_scores = [0.98]

        def search(self, q, k=5):
            return [chunk]

    monkeypatch.setattr(agent, "get_retriever", lambda: FakeRetriever())
    student = FakeStudent(["Banks must keep at least 95 percent [1].", "Banks must keep at least 99 percent [1]."])
    res = agent.ask("Minimum CRR?", student, agent.build_graph(student))
    assert res["answer"] == "Banks must keep at least 99 percent [1]."
    assert any("not in the passages" in t for t in res["trace"])


def test_agent_refuses_on_weak_evidence(monkeypatch):
    import niyam.agent as agent

    class Weak:
        last_scores = [0.05]

        def search(self, q, k=5):
            return []

    monkeypatch.setattr(agent, "get_retriever", lambda: Weak())
    student = FakeStudent(["ELSS lock-in SEBI"])          # the one rewrite call
    res = agent.ask("SEBI ELSS lock-in?", student, agent.build_graph(student))
    assert res["refused"] and res["answer"] == REFUSAL
    assert any(t.startswith("rewrite") for t in res["trace"])
