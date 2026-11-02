"""Reliability telemetry: reply-shape extraction, flags, per-model counters, dashboard payload.

Runs against a copy of gateway.py so the live usage.json is never touched:
    python3 -m pytest tests/test_reliability.py -q
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GATEWAY = os.path.join(os.path.dirname(HERE), "gateway.py")


@pytest.fixture
def gw(tmp_path):
    shutil.copy(GATEWAY, tmp_path / "gateway.py")
    shutil.copy(os.path.join(os.path.dirname(GATEWAY), "telemetry.py"), tmp_path / "telemetry.py")
    shutil.copy(os.path.join(os.path.dirname(GATEWAY), "health.py"), tmp_path / "health.py")
    (tmp_path / "usage.json").write_text(json.dumps({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                                                     "by_model": {}, "since": "2026-09-22", "months": {}}))
    spec = importlib.util.spec_from_file_location("gw_under_test", tmp_path / "gateway.py")
    mod = importlib.util.module_from_spec(spec)
    saved_argv, sys.argv = sys.argv, ["gateway.py"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved_argv
    mod.log = lambda *a: None
    mod.load_usage()
    return mod


def native(content="", thinking="", tool_calls=None, done_reason="stop"):
    msg = {"role": "assistant", "content": content}
    if thinking:
        msg["thinking"] = thinking
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return json.dumps({"model": "m", "message": msg, "done": True, "done_reason": done_reason,
                       "prompt_eval_count": 10, "eval_count": 20}).encode()


def ndjson(chunks, done_reason="stop"):
    lines = [json.dumps({"message": {"role": "assistant", **c}, "done": False}) for c in chunks]
    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                             "done_reason": done_reason, "prompt_eval_count": 5, "eval_count": 7}))
    return ("\n".join(lines) + "\n").encode()


def test_shape_single_json(gw):
    c, t, tc, text = gw.extract_reply_shape(native("Nf3", thinking="let me think"))
    assert (c, t, tc, text) == (3, 12, 0, "Nf3")


def test_shape_streamed_sums_chunks_and_tool_calls(gw):
    buf = ndjson([{"content": "he"}, {"content": "llo"}, {"thinking": "hmm"},
                  {"content": "", "tool_calls": [{"function": {"name": "x"}}]}])
    assert gw.extract_reply_shape(buf) == (5, 3, 1, "hello")


def test_flags_empty_reasoning_when_cap_cut_the_reasoning(gw):
    shape = gw.extract_reply_shape(native("", thinking="x" * 8000, done_reason="length"))
    assert gw.reply_flags(shape, "length", False) == {"empty", "empty_reasoning", "capped"}


def test_flags_plain_empty_and_tool_call_is_not_empty(gw):
    assert gw.reply_flags(gw.extract_reply_shape(native("")), "stop", False) == {"empty"}
    tc = [{"function": {"name": "read", "arguments": {}}}]
    assert gw.reply_flags(gw.extract_reply_shape(native("", tool_calls=tc)), "stop", False) == set()


def test_flags_bad_json_only_when_schema_requested(gw):
    shape = gw.extract_reply_shape(native("not json {"))
    assert gw.reply_flags(shape, "stop", True) == {"bad_json"}
    assert gw.reply_flags(shape, "stop", False) == set()
    assert gw.reply_flags(gw.extract_reply_shape(native('{"verdict": "APPROVE"}')), "stop", True) == set()


def test_counters_land_per_model_all_time_and_per_month(gw):
    gw.add_usage("qwen", 10, 20, {"empty", "empty_reasoning", "capped"})
    gw.add_usage("qwen", 10, 20, set())
    gw.add_usage("qwen", 10, 20, {"bad_json"})
    gw.add_usage("gemma", 10, 20, set())
    s = gw.compute_savings()
    q = next(m for m in s["by_model"] if m["model"] == "qwen")
    assert (q["rel_req"], q["empty"], q["empty_reasoning"], q["capped"], q["bad_json"]) == (3, 1, 1, 1, 1)
    g = next(m for m in s["by_model"] if m["model"] == "gemma")
    assert (g["rel_req"], g["empty"], g["bad_json"]) == (1, 0, 0)
    cur = next(m for m in s["months"] if m["ym"] == s["current_month"])
    mq = next(m for m in cur["by_model"] if m["model"] == "qwen")
    assert mq["rel_req"] == 3 and mq["empty_reasoning"] == 1
    on_disk = json.load(open(os.path.join(os.path.dirname(gw.__file__), "usage.json")))
    assert on_disk["by_model"]["qwen"]["empty_reasoning"] == 1


def test_legacy_rows_without_counters_are_zero_not_missing(gw):
    with gw._usage_lock:
        gw._usage["by_model"]["old"] = {"req": 5, "in": 1, "out": 1}
    row = next(m for m in gw.compute_savings()["by_model"] if m["model"] == "old")
    assert row["rel_req"] == 0 and row["empty"] == 0


def test_warmup_load_requests_are_not_empty_replies(gw):
    shape = gw.extract_reply_shape(native(""))
    assert gw.reply_flags(shape, "load", False) == set()
    assert gw.reply_flags(shape, "unload", False) == set()


def test_daily_buckets_and_month_spans(gw):
    """Every generation lands in a day bucket; a month reports the days it was
    counted over (so per-day rates compare a partial month with a full one)."""
    gw.add_usage("qwen", 1_000_000, 100_000)
    gw.add_usage("qwen", 1_000_000, 0)
    s = gw.compute_savings()
    assert s["today"] == gw.date.today().isoformat()
    assert s["daily_since"] == s["today"]
    saved = round(2 * 3.0 + 0.1 * 15.0, 4)
    assert s["days"] == [{"d": s["today"], "req": 2, "in": 2_000_000, "out": 100_000,
                          "saved": saved, "gpu_saved": 0.0, "avoided": saved}]
    cur = next(m for m in s["months"] if m["ym"] == s["current_month"])
    assert cur["current"] and cur["end"] == s["today"]
    assert cur["days"] >= 1 and cur["days"] + cur["remaining_days"] <= cur["days_in_month"]
    # persisted, and dropped again by a reset
    assert json.load(open(gw.USAGE_FILE))["days"][s["today"]]["req"] == 2
    with gw._usage_lock:
        gw._usage.update({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                          "by_model": {}, "months": {}, "days": {}})
    assert gw.compute_savings()["days"] == []


def test_legacy_split_gets_its_real_span(gw):
    """A usage.json split before spans existed: the August bucket covers Aug 19 - Sep 3,
    not the calendar month, and September starts where it ends."""
    leg = gw.LEGACY_SPLIT
    with gw._usage_lock:
        gw._usage["months"] = {leg["ym"]: {"req": 1, "in": 1, "out": 1, "by_model": {}, "note": leg["note"]},
                               "2026-09": {"req": 1, "in": 1, "out": 1, "by_model": {}, "note": "from Sep 3"}}
        gw._usage["requests"] = 2
        gw._usage["since"] = "2026-08-19"
    gw.migrate_months()
    ms = {m["ym"]: m for m in gw.compute_savings()["months"]}
    assert (ms["2026-08"]["start"], ms["2026-08"]["end"], ms["2026-08"]["days"]) == ("2026-08-19", "2026-09-03", 16)
    assert ms["2026-09"]["start"] == "2026-09-03"
