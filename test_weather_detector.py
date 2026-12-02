#!/usr/bin/env python3
"""Deterministic weather detector tests (Wave 3 #9).

server.py imports torch at module level, which is not installed in
this sandbox, so the weather block is extracted by source markers
(from the deterministic-weather header to its end marker) and exec'd
with re + json + time + urllib — the detector needs nothing else. If
the markers move, this test fails loudly instead of silently testing
stale code. The live Open-Meteo fetch is faked at urlopen: the
detector, geocode, and formatting are tested; the real fetch was
verified live with curl on 2026-12-01 (Memphis geocode + forecast
both 200 with real values).
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path("/home/hatch/workspace/nae1-inference")
src = (HERE / "server.py").read_text().splitlines()
start = next(i for i, l in enumerate(src)
             if l.startswith("# ------------------------------------------------------- deterministic weather"))
end = next(i for i, l in enumerate(src)
           if "end deterministic weather" in l)
ns = {"re": re, "json": json, "time": time, "urllib": urllib}
exec("\n".join(src[start:end + 1]), ns)
detect = ns["detect_weather"]
fetch = ns["fetch_weather"]
fmt = ns["format_weather"]
answer = ns["weather_answer"]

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


# --- fake Open-Meteo ------------------------------------------------------
GEO_MEMPHIS = {
    "results": [{
        "id": 4641239, "name": "Memphis", "latitude": 35.14953,
        "longitude": -90.04898, "country": "United States",
        "admin1": "Tennessee", "timezone": "America/Chicago",
        "population": 633104,
    }],
    "generationtime_ms": 0.17,
}
FORECAST_MEMPHIS = {
    "latitude": 35.15, "longitude": -90.05,
    "timezone": "America/Chicago",
    "current": {"time": "2026-12-01T18:45", "temperature_2m": 51.5,
                "relative_humidity_2m": 61, "apparent_temperature": 46.2,
                "weather_code": 0, "wind_speed_10m": 6.1},
    "daily": {"time": ["2026-12-01", "2026-12-02", "2026-12-03"],
              "weather_code": [0, 1, 61],
              "temperature_2m_max": [63.0, 58.0, 55.0],
              "temperature_2m_min": [44.0, 41.0, 39.0],
              "precipitation_probability_max": [10, 20, 0]},
}
GEO_NONE = {"generationtime_ms": 0.1}


class _FakeResp:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_real_urlopen = urllib.request.urlopen


def _fake_urlopen(req, timeout=10):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    low = url.lower()
    if "geocoding-api.open-meteo.com" in low:
        if "nowhereville" in low or "name=zzqx" in low:
            return _FakeResp(GEO_NONE)
        return _FakeResp(GEO_MEMPHIS)
    if "api.open-meteo.com" in low:
        return _FakeResp(FORECAST_MEMPHIS)
    raise AssertionError("unexpected url: " + url)


def _fail_urlopen(req, timeout=10):
    raise OSError("network down")


# --- detector -------------------------------------------------------------
DETECTS = [
    ("what's the weather in Memphis", "Memphis"),
    ("what is the weather in Memphis", "Memphis"),
    ("whats the weather in memphis", "memphis"),
    ("how's the weather in Memphis", "Memphis"),
    ("weather in Memphis", "Memphis"),
    ("what's the weather forecast in Memphis", "Memphis"),
    ("weather forecast for Memphis", "Memphis"),
    ("check the weather", ""),
    ("what's the weather", ""),
    ("what is the weather", ""),
    ("will it rain tomorrow", ""),
    ("will it rain tomorrow in Memphis", "Memphis"),
    ("will it rain in Memphis tomorrow", "Memphis"),
    ("is it going to rain in Memphis", "Memphis"),
    ("what's the temperature in Memphis", "Memphis"),
    ("what's the weather in Memphis today", "Memphis"),
    ("what's the weather in New York", "New York"),
    ("what's the weather in St. Louis", "St. Louis"),
    ("is it raining", ""),
]
for phrase, want in DETECTS:
    got = detect(phrase)
    check("detect %r" % phrase, got == want, repr(got))

MISSES = [
    "how do I make a weather app",
    "tell me about dogs",
    "the weather is nice today",
    "what's the weather like in the fall",
    "what's the weather in",
    "will it rain on my birthday",
    "hello",
    "",
]
for phrase in MISSES:
    check("miss %r" % phrase, detect(phrase) is None,
          repr(detect(phrase)))

# --- fetch + format (faked urlopen) ---------------------------------------
urllib.request.urlopen = _fake_urlopen
try:
    data = fetch("Memphis")
    check("fetch memphis ok", bool(data and data.get("ok")),
          repr(data))
    check("fetch memphis temp", data and data.get("temp") == 51.5,
          repr(data and data.get("temp")))
    check("fetch memphis place",
          data and data.get("city") == "Memphis"
          and data.get("admin1") == "Tennessee",
          repr(data))
    check("fetch memphis tomorrow rain",
          data and data.get("tom_rain") == 20, repr(data))
    check("fetch unknown place None", fetch("Nowhereville") is None)
    check("fetch unknown name None", fetch("Zzqx") is None)
    out = fmt(data)
    check("format temp+place",
          "51.5°F in Memphis, Tennessee, United States" in out, out)
    check("format condition", "clear sky" in out, out)
    check("format feels-like", "feels like 46.2°F" in out, out)
    check("format wind+humidity",
          "Wind 6.1 mph" in out and "humidity 61%" in out, out)
    check("format today", "Today: high 63°F, low 44°F." in out, out)
    check("format tomorrow",
          "Tomorrow: high 58°F, low 41°F, 20% chance of rain." in out,
          out)
    check("format source", "Source: Open-Meteo, fetched " in out, out)

    ans = answer("what's the weather in Memphis")
    check("answer memphis", ans is not None
          and "51.5°F in Memphis" in ans and "Open-Meteo" in ans,
          repr(ans))
    check("answer no city asks",
          answer("what's the weather") ==
          "Which city? Tell me a place and I'll check the live "
          "weather for it — I don't guess a location.",
          repr(answer("what's the weather")))
    check("answer unknown place",
          answer("what's the weather in Nowhereville") ==
          "I couldn't find a place called Nowhereville — check the "
          "spelling and try again.",
          repr(answer("what's the weather in Nowhereville")))
    check("answer miss None",
          answer("how do I make a weather app") is None)
finally:
    urllib.request.urlopen = _real_urlopen

# --- fetch failure fails open ---------------------------------------------
urllib.request.urlopen = _fail_urlopen
try:
    check("fetch down -> None", fetch("Memphis") is None)
    check("answer down -> None",
          answer("what's the weather in Memphis") is None)
finally:
    urllib.request.urlopen = _real_urlopen

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
