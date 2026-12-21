import json

from conductor.live_replay import rewrite_event


def test_user_and_focus_dropped_volume_gets_hud_off():
    assert rewrite_event({"k": "user", "action": "downvote"}, "x", None) is None
    assert rewrite_event({"k": "focus"}, "x", None) is None
    out = json.loads(rewrite_event({"k": "volume", "music": 3, "hud": True}, "x", "PL"))
    assert out["hud"] is False and out["playlist"] == "PL" and out["enabled"] is True
    assert rewrite_event({"k": "state"}, "raw\n", None) == "raw\n"
