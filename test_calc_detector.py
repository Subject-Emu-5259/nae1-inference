#!/usr/bin/env python3
"""Deterministic calc detector tests (v79: tightened for common phrasings).

server.py imports torch at module level, which is not installed in this
sandbox, so the calc block is extracted by source markers (from
`def _calc_eval` to the deterministic-date header) and exec'd with only
re + ast — the detector needs nothing else. If the markers move, this
test fails loudly instead of silently testing stale code.
"""
import re
import ast
import sys
from pathlib import Path

HERE = Path("/home/hatch/workspace/nae1-inference")
src = (HERE / "server.py").read_text().splitlines()
start = next(i for i, l in enumerate(src) if l.startswith("def _calc_eval"))
end = next(i for i, l in enumerate(src) if "deterministic date" in l)
ns = {"re": re, "ast": ast}
exec("\n".join(src[start:end]), ns)
det = ns["detect_direct_arithmetic"]
ev = ns["_calc_eval"]
fmt = ns["_calc_format"]

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


# (phrase, expected expression, expected answer) — every one of these
# must be detected and must evaluate to the right answer.
DETECTS = [
    ("17+25", "17+25", "42"),
    ("17 + 25", "17 + 25", "42"),
    ("17+25?", "17+25", "42"),
    ("17 + 25?", "17 + 25", "42"),
    ("what is 17+25?", "17+25", "42"),
    ("what is 17+25", "17+25", "42"),
    ("what's 17+25?", "17+25", "42"),
    ("whats 17+25?", "17+25", "42"),       # v79: no-apostrophe opener
    ("whats 17+25", "17+25", "42"),
    ("calculate 17+25", "17+25", "42"),
    ("compute 17+25", "17+25", "42"),
    ("work out 17+25", "17+25", "42"),
    ("how much is 17+25", "17+25", "42"),  # Wave 1 #11: how-much-is opener
    ("how much is 12 + 30", "12 + 30", "42"),
    ("17+25 = ?", "17+25", "42"),           # v79: trailing equation marker
    ("17 + 25 = ?", "17 + 25", "42"),
    ("17+25=", "17+25", "42"),
    ("17+25 =", "17+25", "42"),
    ("17+25 equals?", "17+25", "42"),
    ("17+25 equals ?", "17+25", "42"),
    ("what is 17+25 = ?", "17+25", "42"),
    ("17 plus 25", "17 + 25", "42"),
    ("what's 17 plus 25?", "17 + 25", "42"),
    ("add 17 and 25", "17 + 25", "42"),     # v79: verb phrasings
    ("sum of 17 and 25", "17 + 25", "42"),
    ("subtract 5 from 17", "17 - 5", "12"),
    ("multiply 17 by 25", "17 * 25", "425"),
    ("divide 100 by 4", "100 / 4", "25"),
    ("add seventeen and twenty-five", "17 + 25", "42"),  # v79: hyphenated words
    ("twenty-five plus five", "25 + 5", "30"),
    ("one-hundred + 5", "100 + 5", "105"),
    ("8473*96", "8473*96", "813408"),
    ("8473x96", "8473 * 96", "813408"),     # v79: x between digits
    ("8473X96", "8473 * 96", "813408"),
    ("8473 * 96", "8473 * 96", "813408"),
    ("8473 times 96", "8473 * 96", "813408"),
    ("291 times 64", "291 * 64", "18624"),   # 2026-12-07: reported phrase
    ("291 × 64", "291 * 64", "18624"),       # 2026-12-07: symbol forms
    ("291 ÷ 64", "291 / 64", "4.546875"),
    ("291 over 64", "291 / 64", "4.546875"),  # 2026-12-07: new word forms
    ("what is 291 over 64?", "291 / 64", "4.546875"),
    ("8473 over 96", "8473 / 96", "88.26041667"),
    ("291 add 64", "291 + 64", "355"),
    ("291 subtract 64", "291 - 64", "227"),
    ("291 divide 64", "291 / 64", "4.546875"),
    ("291 multiply 64", "291 * 64", "18624"),
    ("what is 291 multiply 64?", "291 * 64", "18624"),
    ("291 plus 64", "291 + 64", "355"),
    ("291 minus 64", "291 - 64", "227"),
    ("291 divided by 64", "291 / 64", "4.546875"),
    ("291 multiplied by 64", "291 * 64", "18624"),
    ("8473*96 = ?", "8473*96", "813408"),
    ("17+25.", "17+25", "42"),
    ("Calculate 17+25.", "17+25", "42"),
    ("2 + 2", "2 + 2", "4"),
    ("1,000 + 2", "1000 + 2", "1002"),
    ("two plus two", "2 + 2", "4"),
    ("17-25", "17-25", "-8"),               # hyphen between digits stays a minus
    ("17 - 25", "17 - 25", "-8"),
]

for phrase, want_expr, want_ans in DETECTS:
    got = det(phrase)
    check("detect %r" % phrase, got == want_expr, repr(got))
    if got is not None:
        check("answer %r = %s" % (phrase, want_ans),
              fmt(ev(got)) == want_ans, repr(fmt(ev(got))))

# These must still fall through to the model (fail-open, never fail-wrong).
MISSES = [
    "2026-11-12",          # bare date, not subtraction
    "42",                  # bare number, no operator
    "what is 42?",         # no operator
    "17 + 25 = 42",        # statement with a proposed answer, not a question
    "17+25 = 43",
    "2x + 3",              # algebra, not arithmetic
    "solve 2x + 3 = 7",
    "add 17",              # verb form missing its second operand
    "how much is it",      # Wave 1 #11: opener with no expression
    "how much is a coffee",
    "hello",
    "17+25 apples",        # prose after the expression
    "add 64",              # 2026-12-07: new word op, still a fragment
    "291 over",            # trailing operator
    "over 64",             # leading operator
    "291 plus",            # trailing operator
    "multiply 64",         # verb form missing its operand
    "what is the weather?",
    "17 + 25 and then what?",
    "",
]
# "what is 2026-11-12?" is the one deliberate exception: with an opener
# the question is unambiguous, so it IS detected (2026-11-12 = 2003).
for phrase in MISSES:
    check("miss %r" % phrase, det(phrase) is None, repr(det(phrase)))
check("opener + date detects (2026-11-12 = 2003)",
      det("what is 2026-11-12?") == "2026-11-12"
      and fmt(ev(det("what is 2026-11-12?"))) == "2003",
      repr(det("what is 2026-11-12?")))

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
