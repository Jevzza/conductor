"""Your "Wrong music" marks on the trainer (Before / After / After 1 / After 2), used as a rule.

2026-11-30:
the marks were saved with every answer but nothing read them. Now each mark bans the section it fell in, for the
state it was heard in ("Fight → Calm": Before = the fight part, After = the calm part). serves() and the director's
_ok() skip a banned section for that state, so neither the game nor new trainer sets use it there again. The same
section can still play for another state."""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANSWERS = os.path.join(HERE, "review", "ab", "answers.json")


def marks() -> list[tuple[str, float, str]]:
    """(song title, time, state) for every wrong-music mark in your answers."""
    try:
        raw = json.load(open(ANSWERS, encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for a in raw:
        w = a.get("wrong") or {}
        ctx = ((a.get("quad") or {}).get("context") or "")
        if not w or "→" not in ctx:
            continue
        frm, to = [s.strip().lower() for s in ctx.split("→", 1)]
        for parts in w.values():
            for p in parts or []:
                st = frm if p.get("label") == "Before" else to
                if p.get("song") and p.get("t") is not None:
                    out.append((p["song"], float(p["t"]), st))
    return out


def apply(lib) -> int:
    """Tag each marked section with the states it's wrong for (seg.wrong). Returns how many sections."""
    by = {t.title: t for t in lib.tracks}
    tagged = set()
    for title, t, st in marks():
        T = by.get(title)
        if T is None:
            continue
        seg = T.segment_at(t)
        if seg is None:
            continue
        w = getattr(seg, "wrong", None)
        if not isinstance(w, set):
            w = set()
            seg.wrong = w
        w.add(st)
        tagged.add((title, seg.start))
    return len(tagged)


def wrong(seg, st: str) -> bool:
    w = getattr(seg, "wrong", None)
    return bool(w) and st in w
