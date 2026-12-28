"""A replay stops when the graphics card fails; the live game goes on on the processor."""
import pytest
import torch

from conductor import net_director as ND
from conductor.nn import gpu as GPU


def _director(monkeypatch, card_only):
    d = ND.NetDirector.__new__(ND.NetDirector)
    d.cpu_ms, d.net_active, d.card_only, d.errors, d.notes = None, False, card_only, 0, []
    monkeypatch.setattr(GPU, "device", lambda: torch.device("cuda"))
    used = []
    monkeypatch.setattr(GPU, "use", used.append)
    monkeypatch.setattr(d, "_release", lambda: None, raising=False)
    monkeypatch.setattr(d, "_warm_cpu", lambda: used.append("warm"), raising=False)
    return d, used


def test_replay_stops(monkeypatch):
    d, used = _director(monkeypatch, True)
    with pytest.raises(ND.CardLost) as e:
        d._gpu_failed("decide", RuntimeError("CUDA out of memory"))
    assert "out of memory" in str(e.value) and not used
    with pytest.raises(ND.CardLost):                       # raised in the load, seen again by the decision around it
        d._gpu_failed("decide", e.value)


def test_replay_other_errors_as_before(monkeypatch):
    d, used = _director(monkeypatch, True)
    assert d._gpu_failed("decide", ValueError("a bug")) is False and not used


def test_game_goes_on_on_the_processor(monkeypatch):
    d, used = _director(monkeypatch, False)
    assert d._gpu_failed("decide", RuntimeError("CUDA out of memory")) is True
    assert used == ["cpu", "warm"]


def test_default_is_the_game():
    assert ND.NetDirector.card_only is False
