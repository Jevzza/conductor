"""2026-12-20: the net on the processor - a card that fails mid-session, a processor too slow, the gpu_check report.
CPU only: nothing here touches a graphics card."""
import threading
import types

import pytest
import torch

from conductor import app
from conductor import net_director as ND
from conductor.nn import gpu as GPU
from conductor.net_director import NetDirector
from test_net_only import Game, Player, Tr, run


@pytest.fixture(autouse=True)
def dev():
    keep = dict(GPU._DEV)
    yield
    GPU._DEV.clear()
    GPU._DEV.update(keep)


@pytest.fixture
def d(monkeypatch):
    tr = {t: Tr(t) for t in ("a", "b")}
    monkeypatch.setattr(ND, "_known_key", lambda t: t.title)
    from conductor.nn import conductor_net as CN
    monkeypatch.setattr(CN, "_meta", lambda: {k: {} for k in tr})
    d = NetDirector(types.SimpleNamespace(tracks=list(tr.values())))
    d._recent = []
    d._track = lambda k: tr.get(k)
    d.loaded_on = []
    d._load_on = lambda dev: (d.loaded_on.append(dev.type), (types.SimpleNamespace(),))[1]
    d.gs, d.player = Game(), Player(tr["a"], 10.0)
    return d


def test_a_card_that_fails_hands_the_session_to_the_processor(d):
    GPU._DEV["dev"] = torch.device("cuda")          # (only the label: nothing is put on a card)
    ev = threading.Event()
    d.dry_decision = lambda **k: (ev.wait(5), 0.05)[1]   # the processor is fast enough (timed when ev is set)
    decided = []

    def decide(now, pos, stems_only=False):
        if GPU.device().type == "cuda":
            raise RuntimeError("HIP error: invalid device function")
        decided.append(now)
    d._decide = decide
    run(d, 0.0, 13.0)
    assert d._warming is not None and not d.down     # loading on the processor off the loop; the music plays on
    ev.set()
    d._warming["thread"].join(5)
    run(d, 13.0, 20.0)
    assert d.loaded_on[0] == "cuda" and "cpu" in d.loaded_on
    assert GPU.device().type == "cpu" and not d.down and d.off is None
    assert decided, "the net carries on on the processor"
    assert d.notes == [ND.cpu_line(d.cpu_why)] and "RuntimeError" in d.cpu_why
    assert d.cpu_ms == 50


def test_a_processor_too_slow_keeps_conductor_off(d):
    d.start_on_cpu("no graphics card found")
    assert d.notes == ["Conductor: the music net runs on the processor (graphics card: no graphics card found)"]
    d.dry_decision = lambda: 2.5
    why = d.preflight()
    assert why is not None and "2500 ms" in why and d._net is None
    assert app.off_message(why).startswith("Conductor is off on this PC (no graphics card found; the processor takes 2500 ms")
    assert app.on_cpu_instead("no graphics card found") and not app.on_cpu_instead("no Conductor net installed")
    d._decide = lambda *a, **k: None                # in a mission: the take-over finds it too slow -> off, game music
    run(d, 0.0, 15.0)
    assert d.down and d.off and d.notes[-1] == app.off_message(d.off)


def test_only_card_errors_move_to_the_processor(d):
    GPU._DEV["dev"] = torch.device("cuda")
    ev = threading.Event()
    d.dry_decision = lambda **k: (ev.wait(5), 2.5)[1]   # ... and there it is too slow
    d._decide = lambda *a, **k: (_ for _ in ()).throw(KeyError("a bug, not the card"))
    run(d, 0.0, 12.0)
    assert d.down and GPU.device().type == "cuda" and not d.notes   # the usual restart, on the card
    d.down, d.net_active = False, False
    d._decide = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory"))
    run(d, 12.0, 15.0)
    assert GPU.device().type == "cpu" and d._warming is not None
    ev.set()
    d._warming["thread"].join(5)
    run(d, 15.0, 15.5)
    assert GPU.device().type == "cuda" and d.down and d.off is None   # too slow: back to the card's restart, not off


def test_cpu_start_never_crashes_the_app(d):
    d.preflight = lambda: (_ for _ in ()).throw(OSError("torch DLL missing"))
    why = app.cpu_start(d, "no graphics card found")
    assert why == "the net could not start on the processor (OSError: torch DLL missing)"


def test_cuda_and_cuda0_are_the_same_card():
    assert GPU.same(torch.device("cuda"), torch.device("cuda", 0)) and not GPU.same(torch.device("cuda"), torch.device("cpu"))
    assert not GPU.same(torch.device("cuda", 0), torch.device("cuda", 1))


def test_gpu_check_writes_its_report_without_a_card(tmp_path, monkeypatch):
    from conductor import gpu_check as GC
    monkeypatch.setenv("CONDUCTOR_HOME", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(app, "net_switches", lambda: None)
    monkeypatch.setattr(app, "net_fits", lambda: "no graphics card found")
    monkeypatch.setattr(GC, "_net_file", lambda: (True, ["net: stub"]))
    monkeypatch.setattr(GC, "_library", lambda: (None, ["songs: skipped"]))
    GC.main()
    text = (tmp_path / "gpu_check.txt").read_text(encoding="utf-8")
    assert "torch.cuda.is_available(): False" in text and "build:" in text
    assert "net_fits: no graphics card found" in text and "the net tries the processor" in text
    assert GC.HERE not in text
