"""Claude usage history: transcript rows keyed by message id, list-price cost, plan weeks."""
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import claude_usage as cu  # noqa: E402


def _line(mid, out, ts="2026-10-28T15:00:00Z", entry="claude-vscode", model="claude-opus-5-5"):
    return json.dumps({"type": "assistant", "timestamp": ts, "entrypoint": entry,
                       "message": {"id": mid, "model": model, "usage": {
                           "input_tokens": 10, "output_tokens": out, "cache_read_input_tokens": 1_000_000,
                           "cache_creation_input_tokens": 200,
                           "cache_creation": {"ephemeral_1h_input_tokens": 200, "ephemeral_5m_input_tokens": 0}}}})


def test_a_streamed_message_counts_once_with_its_largest_usage(tmp_path):
    proj = tmp_path / "projects" / "-home-cmadrigal-agent-ci"
    proj.mkdir(parents=True)
    f = proj / "s.jsonl"
    f.write_text("\n".join([_line("m1", 5), _line("m1", 300), _line("m2", 50, entry="sdk-cli")]) + "\n")
    db = str(tmp_path / "u.db")
    assert cu.scan([str(tmp_path / "projects")], db) == 3
    with open(f, "a") as fh:                                  # appended later: only the new line is read
        fh.write(_line("m3", 7) + "\n")
    assert cu.scan([str(tmp_path / "projects")], db) == 1
    s = cu.summarize(db, now=datetime(2026, 10, 29, 12).timestamp())
    assert s["all"]["req"] == 3 and s["all"]["out"] == 357
    w = s["weeks"][0]
    assert w["start"] == "2026-10-27" and w["current"] and w["pipeline"] > 0 and w["you"] > w["pipeline"]


def test_cost_is_list_price_with_cache_rates():
    # opus 5.5: 1M in $4, 1M out $20, 1M cache read $0.20, 1M 1h write 2x input
    assert round(cu.cost("claude-opus-5-5", 1e6, 1e6, 1e6, 0, 1e6), 2) == 4 + 20 + 0.2 + 8
    assert cu.price("claude-opus-5") == cu.PRICES["claude-opus-5"]       # not opus-5-5's price


def test_plan_weeks_start_tuesday_0300():
    assert cu.week_start(datetime(2026, 11, 1, 20).timestamp()) == datetime(2026, 10, 27, 3)
    assert cu.week_start(datetime(2026, 11, 3, 2, 59).timestamp()) == datetime(2026, 10, 27, 3)
    assert cu.week_start(datetime(2026, 11, 3, 3, 0).timestamp()) == datetime(2026, 11, 3, 3)
