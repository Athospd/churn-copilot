"""Part 7: guardrails around one answer. Cheap checks in code, run after the model replies (and one before it).

    flags = check(answer, bodies)   # bodies: {chunk id: text} of the retrieved excerpts
    answer = apply(answer, flags)   # any flag turns the answer into a refusal
"""
import re

from rag import Answer

# the model says the docs don't cover it, in words, while flagging the answer as answered
SAYS_NOT_COVERED = re.compile(r"\b(don't|do not|doesn't|does not)\s+(cover|mention|contain|include|say|specify|explain)\b"
                              r"|\bnot (covered|mentioned|in the (docs|excerpts))\b", re.I)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
REFUSAL = Answer(not_in_docs=True, answer="The docs don't cover this.", sources=[])


def numbers(text):
    # shortcut: only numbers with 3+ digits are checked (1-2 digit ones match too much by chance); widen if small numbers get invented
    out = set()
    for n in NUMBER.findall(text):
        n = n.replace(",", "").rstrip(".")
        if sum(ch.isdigit() for ch in n) >= 3:
            out.add(n)
    return out


def check(ans, bodies):
    """Flags for one answer. bodies maps each retrieved chunk id to its text."""
    if ans.not_in_docs:
        return []
    flags = []
    if SAYS_NOT_COVERED.search(ans.answer):
        flags.append("says not covered")
    if not ans.sources or any(s not in bodies for s in ans.sources):
        flags.append("bad citation")
    if numbers(ans.answer) - numbers("\n".join(bodies.values())):
        flags.append("number not in excerpts")
    return flags


def apply(ans, flags):
    return REFUSAL if flags else ans


if __name__ == "__main__":  # self-check
    b = {"a#x": "Apply complete! Resources: 5 added. Trained on 47,343 rows."}
    ok = Answer(not_in_docs=False, answer="It trained on 47343 rows.", sources=["a#x"])
    assert check(ok, b) == [], check(ok, b)
    assert check(Answer(not_in_docs=False, answer="About 400,506 transactions.", sources=["a#x"]), b) == ["number not in excerpts"]
    assert check(Answer(not_in_docs=False, answer="The excerpts don't mention users.", sources=["a#x"]), b) == ["says not covered"]
    assert check(Answer(not_in_docs=False, answer="Five.", sources=[""]), b) == ["bad citation"]
    assert apply(ok, ["bad citation"]).not_in_docs
    print("guard self-check ok")
