"""2026-12-20: the Conductor net is the only player - hub, mission start, failures, unsupported PCs."""
import types

import pytest

from conductor import app
from conductor import net_director as ND
from conductor.downvotes import Downvotes
from conductor.net_director import NetDirector


class Seg:
    def __init__(self, start, end, role="explore", energy=0.3):
        self.start, self.end, self.role, self.energy = start, end, role, energy
        self.skip = self.bridge = False
        self.user_role = None


class Tr:
    def __init__(self, title, segs=None):
        self.title, self.path = title, f"/m/{title}"
        self.segments = segs if segs is not None else [Seg(0, 30, "combat", 0.9), Seg(30, 60), Seg(60, 90, "combat", 0.9)]
    def _period(self): return 0.5
    def next_bar(self, t): return float(int(t / 2.0) + 1) * 2.0
    def segment_at(self, t): return next((s for s in self.segments if s.start <= t < s.end), self.segments[-1])


class Intent:
    def __init__(self, mode="explore", tier=0):
        self.dynamic, self.mode, self.tier = True, mode, tier


class Game:
    def __init__(self, state="mission", zone=None):
        self.states = {"music_game_state": state, "music_zone": zone, "music_combat": "None"}
        self.params = {"foe_20": 0.0}
    def intent(self, now): return Intent()


class Player:
    def __init__(self, t=None, pos=None):
        self.t, self.pos = t, pos
    def now_playing(self): return self.t
    def position(self): return self.pos


@pytest.fixture
def net(tmp_path, monkeypatch):
    tr = {t: Tr(t) for t in ("a", "b", "c")}
    monkeypatch.setattr(ND, "_known_key", lambda t: t.title)
    from conductor.nn import conductor_net as CN
    monkeypatch.setattr(CN, "_meta", lambda: {k: {} for k in tr})
    dv = Downvotes(str(tmp_path / "d.json"), None); dv.use("P")
    d = NetDirector(types.SimpleNamespace(tracks=list(tr.values())), downvotes=dv)
    d.reseed(3)
    d._recent = []
    d._track = lambda k: tr.get(k)
    loads = []
    d._load = lambda: (loads.append(1), setattr(d, "_net", (types.SimpleNamespace(),)))
    d._release = lambda: setattr(d, "_net", None)
    decided = []
    d._decide = lambda now, pos, stems_only=False: decided.append(now)
    return d, tr, dv, loads, decided


def run(d, t0, t1, step=0.2):
    out, now = [], t0
    while now < t1:
        c = d.tick(d.gs.intent(now), now, d.player.position())
        if c is not None:
            out.append((now, c))
        now += step
    return out


def test_the_hub_is_played_by_the_net(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(zone="hub"), Player(tr["a"], 10.0)
    assert d._stretch() == "hub"
    cues = run(d, 0.0, 14.0)
    assert d.net_active and loads and decided            # the net decides in the hub
    assert not cues                                       # a song was playing: no calm start in the hub
    assert d.state == "calm"                              # its "director" state input


def test_mission_start_is_a_calm_part_of_a_random_song_then_the_net(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(), Player(tr["a"], 10.0)
    cues = run(d, 0.0, 14.0)
    assert len(cues) == 1 and cues[0][0] == 0.0
    c = cues[0][1]
    assert c.reason == "start:calm" and c.track is not tr["a"] and c.start == 30.0     # the calm part, another song
    assert c.style == "blend" and c.route["style"] == "xfade2" and c.at == 12.0      # a 2-bar blend on a bar line
    assert d.net_active and decided and min(decided) >= ND.WARM_S                    # then the net takes over


def test_nothing_playing_starts_a_calm_part(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(state="loading"), Player(None, None)                     # app start, not in a net stretch
    cues = run(d, 0.0, 1.0)
    assert len(cues) == 1 and cues[0][1].reason == "start:calm" and cues[0][1].route is None
    assert cues[0][1].start == 30.0 and not loads


def test_calm_start_never_picks_a_downvoted_song(net):
    d, tr, dv, loads, decided = net
    dv.add("P", tr["b"])
    d.gs, d.player = Game(), Player(tr["a"], 10.0)
    for s in range(20):
        d.reseed(s)
        d._calm_next, d._last_calm = "test", -1e9
        assert d._calm_tick(0.0, 10.0).track is tr["c"]


def test_downvote_before_the_net_is_a_calm_start_to_another_song(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(state="loading"), Player(tr["a"], 10.0)
    assert run(d, 0.0, 1.0) == []
    dv.add("P", tr["a"])
    d.leave()
    cues = run(d, 1.0, 2.0)
    assert len(cues) == 1 and cues[0][1].track is not tr["a"] and getattr(cues[0][1], "forced", None) == "downvote"


def test_a_failing_net_is_out_then_restarted(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(zone="hub"), Player(tr["a"], 10.0)
    def boom(now, pos, stems_only=False):
        raise ValueError("a bug in a decision")             # not a card error (those move to the processor)
    d._decide = boom
    run(d, 0.0, 11.0)
    assert d.down and not d.net_active and d._net is None and d.errors == 1
    until = d._down_until
    assert abs(until - (10.6 + ND.RESTART_S)) < 0.3
    assert run(d, 11.0, until - 0.2) == [] and d.down    # out: nothing decided while it waits
    d._decide = lambda now, pos, stems_only=False: decided.append(now)
    n = len(loads)
    run(d, until, until + 0.4)
    assert not d.down and not d.net_active and len(loads) == n    # back, but it reads the game first (nothing loaded yet)
    run(d, until + 0.4, until + ND.WARM_S + 1.0)
    assert d.net_active and decided and len(loads) == n + 1      # then takes over (and loads) as at any stretch start


def test_failures_in_a_row_wait_longer(net):
    d, tr, dv, loads, decided = net
    d._fail("decide", 0.0)
    assert d._down_until == ND.RESTART_S
    d._fail("restart", 0.0)
    assert d._down_until == 2 * ND.RESTART_S
    for _ in range(10):
        d._fail("restart", 0.0)
    assert d._down_until == ND.RESTART_MAX_S


def test_status_is_idle_while_conductor_is_out(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "STATUS_PATH", str(tmp_path / "status.txt"))
    dv = Downvotes(str(tmp_path / "d.json"), None); dv.use("P")
    app._write_status(Tr("a"), dv, idle=True)
    lines = open(tmp_path / "status.txt", encoding="utf-8").read().split("\n")
    assert lines[0] == "" and lines[1] == "idle"         # the mod lets the game's own music play


@pytest.mark.parametrize("probe, ok", [
    ({"hip": False, "gpus": [{"name": "RTX", "mb": 24564, "cc": 8.6}]}, True),
    ({"hip": True, "gpus": [{"name": "Radeon", "mb": 16368, "cc": 11.0}]}, True),     # AMD (ROCm) is supported
    ({"hip": False, "gpus": [{"name": "small", "mb": 6144, "cc": 8.6}]}, False),
    ({"hip": False, "gpus": [{"name": "old", "mb": 8192, "cc": 6.1}]}, False),
    ({"hip": False, "gpus": []}, False),
    (None, False),
])
def test_graphics_card_check(tmp_path, monkeypatch, probe, ok):
    m = tmp_path / "net.pt"; m.write_bytes(b"x")
    monkeypatch.setenv("CONDUCTOR_MODEL", str(m))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(app, "_gpu_probe", lambda: probe)
    monkeypatch.setattr(app, "_smi_mb", lambda: None)
    assert (app.net_fits() is None) == ok


def test_no_supported_card_keeps_conductor_off(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CONDUCTOR_NET", raising=False)
    m = tmp_path / "net.pt"; m.write_bytes(b"x")
    monkeypatch.setenv("CONDUCTOR_MODEL", str(m))
    monkeypatch.setattr(app, "_gpu_probe", lambda: None)
    monkeypatch.setattr(app, "_smi_mb", lambda: None)
    why = app.net_on({"net_director": "auto"})
    assert why == "no graphics card found"
    assert why
    msg = app.off_message(why)
    assert "8 GB or more (NVIDIA, or AMD on a supported setup)" in msg and "nvidia-smi" not in msg
    seen = []
    monkeypatch.setattr(app, "_write_status", lambda t, dv, idle=False: seen.append(idle))
    monkeypatch.setattr(app, "_game_running", lambda image: False)
    monkeypatch.setattr(app, "file_last_session", lambda: None)
    monkeypatch.setattr(app, "STATUS_PATH", str(tmp_path / "status.txt"))
    app._off(types.SimpleNamespace(background=True), {"game_process": "Darktide.exe"}, why)
    assert seen and all(seen)                             # heartbeat with "idle": the game's music plays
    assert app._feedback["text"] == msg and msg in capsys.readouterr().out


def test_config_switch_off_and_on(monkeypatch):
    monkeypatch.delenv("CONDUCTOR_NET", raising=False)
    assert app.net_on({"net_director": False}).startswith("switched off")
    assert app.net_on({"net_director": True}) is None


# ── 2026-12-20 review fixes ──────────────────────────────────────────────────────────────────────────────────────
def _one_song(net, titles, playing, downvoted=()):
    d, tr, dv, loads, decided = net
    d.lib = types.SimpleNamespace(tracks=[tr[t] for t in titles])
    for t in downvoted:
        dv.add("P", tr[t])
    d.gs, d.player = Game(), Player(tr[playing], 10.0)
    return d, tr, dv, loads, decided


def test_one_song_playlist_starts_on_its_own_calm_part_then_the_net(net):
    d, tr, dv, loads, decided = _one_song(net, ["a"], "a")
    cues = run(d, 0.0, ND.WARM_S + 1.0)
    assert len(cues) == 1 and cues[0][1].track is tr["a"] and cues[0][1].start == 30.0    # its calm part
    assert d._calm_next is None and d.net_active and decided


def test_other_song_downvoted_starts_on_the_playing_songs_calm_part(net):
    d, tr, dv, loads, decided = _one_song(net, ["a", "b"], "a", downvoted=["b"])
    cues = run(d, 0.0, ND.WARM_S + 1.0)
    assert len(cues) == 1 and cues[0][1].track is tr["a"]
    assert d._calm_next is None and d.net_active


def test_no_calm_part_anywhere_lets_the_net_take_over(net, capsys):
    d, tr, dv, loads, decided = _one_song(net, ["a"], "a")
    tr["a"].segments = [Seg(0, 90, "combat", 0.9)]                       # nothing calm in the only song
    cues = run(d, 0.0, ND.WARM_S + 1.0)
    assert cues == [] and d._calm_next is None and d.net_active and decided
    assert "no song to start" in capsys.readouterr().out


def test_downvote_before_take_over_with_nothing_eligible_is_not_stuck(net):
    d, tr, dv, loads, decided = _one_song(net, ["a"], "a")
    d.gs = Game(state="loading")
    run(d, 0.0, 1.0)
    dv.add("P", tr["a"])
    d.leave()
    run(d, 1.0, 2.0)
    assert d._calm_next is None                                          # not left pending forever
    d.gs = Game()
    run(d, 2.0, 2.0 + ND.WARM_S + 6.0)
    assert d._calm_next is None and d.net_active


def test_restart_outside_a_stretch_loads_nothing(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(state="loading"), Player(tr["a"], 10.0)
    d.down, d._down_until = True, 1.0
    n = len(loads)
    run(d, 0.0, 3.0)
    assert not d.down and len(loads) == n and d._net is None            # no VRAM held while idle


def test_hub_to_mission_is_a_new_stretch_for_the_calm_start(net):
    d, tr, dv, loads, decided = net
    d.gs, d.player = Game(zone="hub"), Player(tr["a"], 10.0)
    run(d, 0.0, 12.0)
    assert d.net_active
    d.gs = Game()                                                         # straight from the hub into a mission
    cues = run(d, 12.0, 13.0)
    assert cues and cues[0][1].reason == "start:calm"


def test_net_down_fades_out_and_says_so(monkeypatch):
    said = []
    monkeypatch.setattr(app, "_say", lambda m: said.append(m))
    mix = {"cinematic": False}
    director = types.SimpleNamespace(down=True)
    assert app._net_watch(director, mix) == (True, True)
    assert app._game_music(mix) and said                                  # faded out, the chat says why
    assert app._net_watch(director, mix) == (True, False) and len(said) == 1
    director.down = False
    assert app._net_watch(director, mix) == (False, True) and not app._game_music(mix)


def test_probe_failure_is_not_no_gpu(tmp_path, monkeypatch):
    m = tmp_path / "net.pt"; m.write_bytes(b"x")
    monkeypatch.setenv("CONDUCTOR_MODEL", str(m))
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(app, "_gpu_probe", lambda: None)
    monkeypatch.setattr(app, "_smi_mb", lambda: [24564.0])
    why = app.net_fits()
    assert why.startswith("PyTorch could not") and "PyTorch could not" in app.off_message(why)
    monkeypatch.setattr(app, "_smi_mb", lambda: [4096.0])
    assert app.net_fits() == "the graphics card is too small"
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    assert "ROCR_VISIBLE_DEVICES" in app.net_fits()


def test_state_label_holds_like_the_state_director():
    from conductor.state_label import StateLabel
    L = StateLabel()
    assert L.update("calm", 0.0) == "calm"
    L.busy(2.2)                                                           # a move cued, heard at 2.0
    assert L.update("boss", 1.0) == "calm"                                # nothing changes until it is heard
    L.land(2.0, "build", 40.0, 60.0, 0.5)                                 # a breakdown out of calm: up to 20 s
    assert L.update("fight", 3.0) == "fight"                              # a fight starting out of calm breaks it
    L.land(4.0, "horde", 10.0, 30.0, 0.5)                                 # a part: 3 s
    assert L.update("horde", 5.0) == "fight"                              # held (UP_HOLD and the dwell)
    assert L.update("boss", 5.5) == "boss"                                # a boss breaks every hold


def test_calm_start_really_opens_calm(net):
    """2026-12-23 user: missions opened on intense music (the loud tail of the part before, or the end of the song)."""
    d, tr, dv, loads, decided = net
    tail, end, good = Seg(30, 60), Seg(80, 90), Seg(60, 80)
    b = tr["b"]
    b.segments, b.duration = [Seg(0, 30, "combat", 0.9), tail, good, end], 120.0
    b.rms_db = [-10.0] * 32 + [-22.0] * 58 + [-10.0] * 30           # 30 s: still loud for 2 s; 60 s: quiet from the start
    assert not ND.opens_calm(b, tail) and ND.opens_calm(b, good)
    b.duration = 90.0
    assert not ND.opens_calm(b, end)                                  # the song is nearly over
    b.duration = 120.0
    for t in (tr["a"], tr["c"]):
        t.duration, t.rms_db = 90.0, [-10.0] * 90                    # their calm parts are as loud as the rest
    d.gs, d.player = Game(), Player()
    for s in range(20):
        d.reseed(s)
        d._calm_next, d._last_calm = "test", -1e9
        c = d._calm_tick(0.0, None)
        assert c.track is b and c.start in (60.0, 80.0)
