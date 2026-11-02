"""Image chat: the writer's JSON is checked, an edit references the last picture, sessions persist."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import imagechat as ic  # noqa: E402


def test_writer_reply_is_parsed_and_normalised():
    d = ic._parse('Sure!\n{"mode": "bogus", "prompt": "a cat", "aspect": "huge", "reply": "ok"}')
    assert (d["mode"], d["aspect"], d["prompt"]) == ("new", "square", "a cat")
    try:
        ic._parse('{"mode": "new", "prompt": ""}')
    except ValueError:
        pass
    else:
        raise AssertionError("an empty prompt must be refused")


def test_an_edit_conditions_on_the_reference_picture():
    g = ic.flux2_graph("fix the hand", 1024, 1024, 7, "imagechat/x/001", repair=False, ref_image="ref.png")
    assert g["ref"]["inputs"]["image"] == "ref.png"
    assert g["pos"]["inputs"]["conditioning"] == ["refc", 0] and "save_fixed" not in g
    plain = ic.flux2_graph("a cat", 1024, 1024, 7, "imagechat/x/000")
    assert "ref" not in plain and plain["pos"]["inputs"]["conditioning"] == ["enc", 0]
    assert plain["save_fixed"]["inputs"]["images"] == ["up2", 0]


def test_sessions_persist_and_ids_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, "SESS_DIR", str(tmp_path))
    monkeypatch.setattr(ic, "_ensure_worker", lambda: None)
    monkeypatch.setattr(ic, "_jobs", type("Q", (), {"put": lambda self, x: None})())
    sid, i = ic.send("a lighthouse at dusk")
    sid2, j = ic.send("make it stormy", sid)
    assert sid2 == sid and (i, j) == (0, 1)
    s = ic.load(sid)
    assert [t["text"] for t in s["turns"]] == ["a lighthouse at dusk", "make it stormy"]
    assert ic.sessions()[0]["turns"] == 2
    for bad in ("../etc", "x" * 12):
        try:
            ic.load(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_history_tells_the_writer_what_was_rendered():
    s = {"turns": [{"text": "a cat", "prompt": "A tabby cat", "mode": "new", "aspect": "square", "status": "done"},
                   {"text": "make it orange"}]}
    h = ic._history(s, 1)
    assert "USER: a cat" in h and "YOU (new, square): A tabby cat" in h
