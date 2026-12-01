#!/usr/bin/env python3
"""Deterministic date detector tests (Dec 1, 2026: 'what today is').

Mirrors test_calc_detector.py: server.py imports torch at module level,
which is not installed in this sandbox, so the date block is extracted
by source markers (from the 'deterministic date' header to `def
exec_tool`) and exec'd with only re + datetime — the detector needs
nothing else. If the markers move, this test fails loudly instead of
silently testing stale code.

'Today' is pinned to Tuesday, December 1, 2026 via a system message
(the same 'Today is <date>' line the serving path supplies), so the
expected answers are fixed, not host-date dependent.
"""
import datetime
import re
import sys
from pathlib import Path

HERE = Path("/home/hatch/workspace/nae1-inference")
src = (HERE / "server.py").read_text().splitlines()
start = next(i for i, l in enumerate(src) if "deterministic date" in l)
end = next(i for i, l in enumerate(src) if l.startswith("def exec_tool"))
ns = {"re": re, "datetime": datetime}
exec("\n".join(src[start:end]), ns)
det = ns["detect_direct_date"]

# Fixed today: Tuesday, December 1, 2026.
TODAY = [{"role": "system", "content": "Today is Tuesday, December 1, 2026."}]
WANT_TODAY = "Today is Tuesday, December 1, 2026."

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


# (phrase, expected answer) — every one of these must be detected.
DETECTS = [
    ("what today is", WANT_TODAY),          # Dec 1: Dre's report
    ("what today is?", WANT_TODAY),
    ("what is today", WANT_TODAY),
    ("what is today?", WANT_TODAY),
    ("whats today", WANT_TODAY),
    ("whats today?", WANT_TODAY),
    ("what's today?", WANT_TODAY),
    ("whats today is", WANT_TODAY),
    ("what day is it?", WANT_TODAY),
    ("what is the date?", WANT_TODAY),
    ("whats todays date?", WANT_TODAY),
    ("todays date", WANT_TODAY),
    ("what date is it today?", WANT_TODAY),
    ("what day is today", WANT_TODAY),
    ("what date is tomorrow?",
     "Tomorrow is Wednesday, December 2, 2026."),
    ("what date is yesterday?",
     "Yesterday was Monday, November 30, 2026."),
    ("what day of the week is September 1, 2025?",
     "September 1, 2025 is a Monday."),
    ("what date is it in two days?",
     "In two days it will be Thursday, December 3, 2026."),
]

for phrase, want in DETECTS:
    got = det(phrase, TODAY)
    check("detect %r" % phrase, got == want, repr(got))

# These must still fall through to the model (fail-open, never fail-wrong).
MISSES = [
    "what today is the plan",   # end anchor: longer sentence, no fire
    "what is today in history",  # end anchor: longer sentence, no fire
    "what is August 31, 2025?",  # bare date, not a date question
    "what time is it?",         # time, not date — the time layer's job
    "hello",
    "",
]
for phrase in MISSES:
    check("miss %r" % phrase, det(phrase, TODAY) is None,
          repr(det(phrase, TODAY)))

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
