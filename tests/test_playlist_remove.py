"""2026-12-23: a removed playlist stays off the list though its folder is still there, and comes back when it is added again."""
import json

from conductor import playlists as P


def test_remove_rename_and_back(tmp_path, monkeypatch):
    data = tmp_path / "lists"
    for n in ("A", "B", "C"):
        (data / n).mkdir(parents=True); (data / n / "x.mp3").write_bytes(b"x")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"playlists": {n: str(data / n) for n in "ABC"}, "playlist": "A"}))
    monkeypatch.setattr(P, "CONFIG_PATH", str(cfg)); monkeypatch.setattr(P, "DATA", str(data)); monkeypatch.setattr(P, "INDEX_PATH", str(tmp_path / "p.txt"))
    names = lambda: [r[0] for r in P.write_index()]
    assert P.remove("B") and not P.remove("A") and not P.remove("nope")      # not the one that plays
    assert names() == ["A", "C"] and (data / "B" / "x.mp3").exists()
    assert P.rename("C", "C all") and names() == ["A", "C all"]
    P.register("B", str(data / "B"))
    assert names() == ["A", "C all", "B"] and not json.loads(cfg.read_text())["removed_playlists"]
