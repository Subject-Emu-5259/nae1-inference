#!/usr/bin/env python3
"""Identity lock tests for the NEA1 backend (Wave 1 #12).

server.py imports torch at module level, which is not installed in this
sandbox, so the identity block is extracted by source markers and exec'd
with only re — the function needs nothing else. If the markers move, this
test fails loudly instead of silently testing stale code. The chat()
hook itself cannot run here (it needs the model), so the test asserts by
source order that the hook sits after the date hook and before generation.
"""
import re
import sys
from pathlib import Path

HERE = Path("/home/hatch/workspace/nae1-inference")
src = (HERE / "server.py").read_text()
start = src.index("# Identity lock (Wave 1 #12)")
end = src.index("def detect_direct_date")
ns = {"re": re}
exec(src[start:end], ns)
ident = ns["_identity_answer"]

PASS = 0
FAIL = 0

NAE2 = "I'm Nae2, built by NeuralAI — my creator is De'Andrew Harris."
NEA1 = "I'm NEA1, built from scratch by NeuralAI — my creator is De'Andrew Harris."


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


# (text, model, expected) — the backend serves NEA1, so "you" is NEA1;
# a named Nae2 question still answers for Nae2.
CASES = [
    ("who are you", "nea1", NEA1),
    ("who made you", "nea1", NEA1),
    ("who created you", "nea1", NEA1),
    ("who built you", "nea1", NEA1),
    ("who is your creator", "nea1", NEA1),
    ("what are you", "nea1", NEA1),
    ("who is nea1", "nea1", NEA1),
    ("who is nae2", "nea1", NAE2),
    ("who made nae2", "nea1", NAE2),
    ("what is nea1", "nea1", NEA1),
    ("are you nae2", "nea1", NAE2),
]
for text, model, wanted in CASES:
    got = ident(text, model)
    check("identity %r" % text, got == wanted,
          "got=%r wanted=%r" % (got, wanted))

for text in ("who are you really", "tell me about yourself",
             "who made the iphone", "what are you doing",
             "who is neuralai", ""):
    check("identity-neg %r" % text, ident(text, "nea1") is None,
          "got=%r" % (ident(text, "nea1"),))

# The chat() hook: after the date hook, before generation (MIND-1).
hook = src.index("identity_reply = _identity_answer")
date_hook = src.index("date_reply = detect_direct_date")
recall = src.index("# MIND-1 recall")
check("chat() identity hook is after the date hook", hook > date_hook)
check("chat() identity hook is before generation", hook < recall)
check("chat() identity hook returns the deterministic tool call",
      '"tool": "identity"' in src[hook:hook + 800])

print("identity lock (backend): %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
