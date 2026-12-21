import json
import types

import numpy as np

from conductor import app, changelog, mark_data
from conductor.downvotes import Downvotes
from conductor.net_director import NetDirector


class Tr:
    def __init__(self, title): self.title = title; self.path = f"/m/{title}"
    def _period(self): return 0.5


def make(tmp_path, titles=("a", "b", "c")):
    tr = {t: Tr(t) for t in titles}
    dv = Downvotes(str(tmp_path / "d.json"), None); dv.use("P")
    d = NetDirector(types.SimpleNamespace(tracks=list(tr.values())), downvotes=dv)
    d._track = lambda k: tr.get(k)
    return d, dv, tr


def cand(kind, to, name=None):
    return (name or f"{kind} x", [], None, None, 0.0, to, kind)


def test_ask_is_none_without_leave(tmp_path):
    d, dv, tr = make(tmp_path)
    assert d._ask({"key": "a"}, [cand("2-bar blend", "b")]) == (None, False)


def test_leave_offers_only_blended_changes_to_songs_not_downvoted(tmp_path):
    d, dv, tr = make(tmp_path)
    dv.add("P", tr["c"])
    d.net_active, d._song = True, ("a", 0.0)
    d.leave()
    c = [cand("stay", "a"), cand("2-bar blend", "a"), cand("2-bar blend", "b"), cand("2-bar blend", "c"),
         cand("punch in", "b", "punch in [cut] x"), cand("layer", "b")]
    mask, must = d._ask({"key": "a"}, c)
    assert must is True and list(mask) == [False, False, True, False, False, False]
    assert d._leave["tries"] == 0
    d._ask({"key": "a"}, [cand("stay", "a")])
    assert d._leave["tries"] == 1 and d._leave_cadence() == 0.5


def test_downvote_with_no_way_out_plays_on_after_its_tries(tmp_path):
    """The net in charge, an all-false mask: asked again for LEAVE_TRIES decisions, then the leave is dropped (logged)
    and the song plays on. Never another director."""
    from conductor import net_director as ND
    d, dv, tr = make(tmp_path)
    d.net_active, d._song = True, ("a", 0.0)
    d.leave()
    for i in range(ND.LEAVE_TRIES - 1):
        mask, must = d._ask({"key": "a"}, [cand("stay", "a"), cand("2-bar blend", "a")])
        assert must is True and not mask.any()
    assert d._leave is not None and d._leave["tries"] == ND.LEAVE_TRIES - 1
    assert d._ask({"key": "a"}, [cand("stay", "a")]) == (None, False)
    assert d._leave is None and not hasattr(d, "inner")


def test_downvote_takes_the_first_way_out(tmp_path):
    d, dv, tr = make(tmp_path)
    d.net_active, d._song = True, ("a", 0.0)
    d.leave()
    d._ask({"key": "a"}, [cand("stay", "a")])
    mask, must = d._ask({"key": "a"}, [cand("stay", "a"), cand("2-bar blend", "b")])
    assert list(mask) == [False, True]                    # the moment it has one, that is all it may play


def test_leave_before_the_net_is_in_charge_is_a_calm_start(tmp_path):
    d, dv, tr = make(tmp_path)
    d.leave()
    assert d._leave is None and d._calm_next == "downvote"


def test_leave_pending_follows_a_hand_back(tmp_path):
    d, dv, tr = make(tmp_path)
    d.net_active = True
    d._song = ("a", 0.0)
    d._leave = {"key": "a", "tries": 1}
    d.player = types.SimpleNamespace(now_playing=lambda: tr["a"])
    d._release = lambda: None
    d._hand_back()
    assert d._leave is None and d._calm_next == "downvote" and not d.net_active


def test_restore_after_a_dropped_cue(tmp_path):
    d, dv, tr = make(tmp_path)
    d._last_move, d._busy_until, d._blend = 2.0, 3.0, None
    snap = app._snap(d)
    d._last_move, d._busy_until, d._blend = 98.0, 70.0, {"key": "b"}      # what a committed move does
    app._restore(d, snap)
    assert d._last_move == 2.0 and d._busy_until == 3.0 and d._blend is None


def test_forced_rows_are_not_read_by_the_marks_page(tmp_path, monkeypatch):
    p = tmp_path / "changes.jsonl"
    p.write_text(json.dumps({"wall": 1.0, "b": "x"}) + "\n" + json.dumps({"wall": 2.0, "b": "y", "forced": "downvote"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(mark_data, "CHANGES", str(p))
    monkeypatch.setitem(mark_data._CHG, "stamp", None)
    assert [r["b"] for r in mark_data._changes()] == ["x"]


def test_record_still_appends_and_tags_forced(tmp_path, monkeypatch):
    monkeypatch.setattr(changelog, "CHANGES", str(tmp_path / "c.jsonl"))
    from conductor.cue import Cue
    c = Cue(track=Tr("b"), start=1.0, fade=0.1, delay=0.0, reason="x")
    changelog.record(c, Tr("a"), 3.0, 1.0, "calm")
    c.forced = "downvote"
    changelog.record(c, Tr("a"), 3.0, 1.0, "calm")
    rows = [json.loads(l) for l in open(tmp_path / "c.jsonl", encoding="utf-8")]
    assert len(rows) == 2 and "forced" not in rows[0] and rows[1]["forced"] == "downvote"
