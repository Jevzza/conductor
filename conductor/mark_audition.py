"""Mission marking, audition: hear Conductor try to follow your marks (2026-12-16).

A recorded mission (or the stretch around the marks) is played through the live path - NetDirector + the real player,
as net_director.snippet drives them - with the installed net. At each mark the director is made to take the move that
carries the mark out; everywhere else the net decides freely (a pick is only refused when it would make a coming
mark impossible to land in time or would land off the music's grid; every refusal is kept in the trace).
Every landing is on the music's grid: hits on a beat, everything else on a bar line.

    python -m conductor.mark_audition render <recording> <mission> [--from T --to T | --whole] [--seed N]
                                             [--reroll-mark ID [--random]] [--reroll-from T] [--fresh]
                                             [--marks FILE] [--tag NAME] [--model FILE]
    python -m conductor.mark_audition check  <recording> <mission> [--tag NAME] [--marks FILE]   same marks + seed again: same audio?
    python -m conductor.mark_audition show   <recording> <mission> [--tag NAME]                  how every mark came out

Times: T and every "t" are the telemetry recording's clock (as the marks). A move the director makes at game time g is
heard LAG_S later in the footage (mark_data.AUDIO_LAG_S: the player's output delay), so every landing here is a "heard"
time = the director's time + LAG_S, and the page plays the audio that much later than its own clock.

How a mark becomes an order (the net still scores; among the moves of the right kind its own highest score wins):
  hit      a hit / big hit / drum fill into a hit / a short insert of the song's big part, landing at the mark
  drop     a jump or blend inside the song onto the start of a big part - or the song's own build-up - landing at the mark
  build    the song's own build-up, a riser, or the drums taken out and back, ENDING at the mark
  calm     a blend or jump to a calmer part; else drums / bass / melody taken out, starting at the mark
  song     a song change (a long blend when one is on offer) landing at the mark
  nothing  NO MUSIC for the whole stretch, left and rejoined as music, not as a volume fade. Way out, first that fits:
           (a) the song's own ending, timed to finish at the stretch's start; (b) a stop on a bar line, the drums
           taken out 4 bars and the bass 2 bars before; (c) a plain fade ending on a bar line (labelled as such).
           Way back in: a part starting on its first bar (a new song when the old one ended), else a plain fade-in.
           How long it really was silent is measured in the rendered audio.
  keep     the song is left playing as it is: "keep" for the whole stretch (drums / bass / melody levels left alone too)
  wrong    about Conductor's own moves: no meaning here, ignored
A move has to start before it lands, so the director is asked more often near a mark (HIT_EVERY / MOVE_EVERY) and takes
the right kind of move at the first decision where it would land within TOL of the mark (not earlier: a later decision
can still land closer). Near a mark the move list is drawn wider too (more songs; those extra moves are not scored).
A mark is never optional: when no move of the right kind can land within ACC of the mark, the mark is carried out on
the player's own levels on the beat / bar line nearest the mark (the "fallback" tier, always possible) and the readout says so:
  hit    drums and bass cut for a beat, slamming back in on the mark      drop   everything brought back to full on the mark
  build  the drums taken out for the two bars before the mark             calm   drums and bass eased out from the mark
  song   any song change on offer, else a plain 6 s crossfade to another song
  (a song without separated drums / bass / melody: the same with the whole music's level)
A point mark inside a stretch (no music / leave as it is) comes first: a calm mark just before a "no music" stretch is
the calm-down into the silence, the first mark inside it is how the music comes back (calm: melody first; hit / drop:
it slams back on the mark; build: it rises into the mark; song change: the silence ends 12 s before it).
A song change and a drop marked at the same instant are one move: a song change landing on the new song's big part.

Locked decisions: every decision (which move, the drums / bass / melody levels it set) is stored in
review/marks/<recording>_m<k>.audition.json. Rendering again replays the stored decisions up to
(first changed mark - MARGIN_S) by name and re-decides from there; a re-roll of one mark keeps everything before that
mark's decision; "re-roll from here" re-decides from a time on with a new seed. The move list of a decision is drawn
from a seed made of (seed, decision time), so the same situation offers the same moves again.
The audio is cache/mark_audition/<recording>_m<k>.<n>.wav (16 bit; its sha1 is in the trace).

Verdicts ("yes, that's it" / "no" per attempt) are kept in review/marks/<recording>_m<k>.verdicts.json - never in the
marks file itself, which this module only reads.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKS = os.path.join(HERE, "review", "marks")
CACHE = os.path.join(HERE, "cache", "mark_audition")
V = 4                           # 2: "nothing" = no music (fade out, silence, back in); "keep" = the old "nothing"
#                                 4 (2026-12-18): back from no music = a song from its start, slow fade-in
LAG_S = 0.25                    # mark_data.AUDIO_LAG_S
STEP = 0.1
PREROLL_S = 40.0                # the director starts this long before the audio (the net takes over after ~11 s)
PAD_S = 20.0                    # audio from this long before the first mark to this long after the last
MARGIN_S = 30.0                 # a changed mark re-decides from this long before it
OPEN = {"hit": 5.5, "drop": 22.0, "build": 22.0, "calm": 22.0, "song": 22.0}    # a mark's window opens this long before it
ACC = {"hit": 0.5, "drop": 2.0, "build": 2.0, "calm": 2.0, "song": 2.0}         # a move later than this: the fallback instead
MORE_S, MORE_SONGS = 14.0, 12   # this close to a mark the move list is drawn wider (more songs)
LEAD_S = 12.0                   # a "no music" stretch starts being prepared this long before it
NEED = {"hit": 0.5, "drop": 9.0, "calm": 9.0, "build": 9.0, "song": 13.0}       # room a mark's own move needs before it
GRID = {"beat": 0.06, "bar": 0.08}                                              # on the grid = within this of a beat / bar line
ROLE = {"peak": "peak", "horde": "big part", "skirmish": "fight part", "build": "build-up", "bridge": "bridge", "explore": "calm part"}
QUIET = 0.004                   # the player's own level under this for 1.5 s: the song has run out
HOLD_S, EASE_S = 12.0, 4.0      # the calm fallback: eased out over EASE_S, held HOLD_S, eased back in
HIT_EVERY, HIT_FINE_S, MOVE_EVERY = 0.4, 2.5, 1.0                               # extra decisions near a mark
LONG_S = 6.0                    # a "long" blend
KINDS = ("hit", "drop", "build", "calm", "song", "nothing", "keep")
FB_ONLY = os.environ.get("CONDUCTOR_MARK_FALLBACK_ONLY") == "1"      # test: every mark by its fallback
SPANS = ("nothing", "keep")     # marks with an end (t_end)
FADE_OUT_S, FADE_IN_S = 4.0, 2.5    # "nothing": drums + bass go first (over 60 % of it), the melody over all of it
FRESH_MIN_S, FRESH_MAX_S = 8.0, 32.0   # 2026-12-18: back from no music, a song from its start fades in this slowly
SILENT = 0.003                  # a 0.1 s block under this level (-50 dB) counts as silent
REC_RE = re.compile(r"^darktide_[0-9A-Za-z_\-]+$")
TAG_RE = re.compile(r"^[0-9A-Za-z_\-]{0,40}$")
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
UP = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}     # gpu_routes.UP


# ── files ───────────────────────────────────────────────────────────────────────────────────────────────────
def _base(rec: str, mission: int, tag: str = "") -> str:
    if not REC_RE.match(rec or "") or not TAG_RE.match(tag or ""):
        raise ValueError("no such recording")
    return f"{rec}_m{int(mission)}" + (f".{tag}" if tag else "")


def marks_path(rec, mission):
    return os.path.join(MARKS, _base(rec, mission) + ".json")


def trace_path(rec, mission, tag=""):
    return os.path.join(MARKS, _base(rec, mission, tag) + ".audition.json")


def verdicts_path(rec, mission):
    return os.path.join(MARKS, _base(rec, mission) + ".verdicts.json")


def status_path(rec, mission, tag=""):
    return os.path.join(CACHE, _base(rec, mission, tag) + ".status.json")


def _jload(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _jsave(path, obj, indent=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=float)
    for _ in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    raise OSError("could not write " + os.path.basename(path))


def read_marks(rec, mission, path=None) -> dict:
    """The marks file as the page saved it (read only). {"span", "marks": [...]}."""
    d = _jload(path or marks_path(rec, mission))
    if not d or not isinstance(d.get("marks"), list):      # 2026-12-18: no marks yet is fine (guesses, or the net alone)
        return {"marks": [], "span": None, "none": True}
    return d


GUESS_GAP_S = 4.0     # a guess this close to one of the user's marks (or stretches) is left out: theirs decides there


def _orders(marks: list) -> list:
    """What of each mark the audition acts on: [{id, kind, t, t_end}] (the "wrong" marks are left out), oldest first."""
    out = []
    for m in marks:
        if m.get("kind") in KINDS and isinstance(m.get("t"), (int, float)):
            o = {"id": str(m.get("id")), "kind": m["kind"], "t": round(float(m["t"]), 2)}
            if m["kind"] in SPANS:
                o["t_end"] = round(float(m.get("t_end") or (o["t"] + 5.0)), 2)
            out.append(o)
    return sorted(out, key=lambda o: (o["t"], o["id"]))


# ── what the page says of a move (never the raw labels) ─────────────────────────────────────────────────────
_PARTS = {"drums out": "drums taken out", "melody only": "drums and bass taken out", "beat only": "melody taken out",
          "drums build": "melody and bass taken out", "music out": "music out"}


def _text(name: str, label: str, to: dict | None) -> tuple:
    """(kind for the page: song / jump / hit / part, plain words)."""
    to = to or {}
    if label in ("layer", "insert"):
        if name.startswith("layer big hit"):
            return "hit", "big hit"
        if name.startswith("layer hit"):
            return "hit", "hit"
        if name.startswith("layer fill"):
            return "hit", "drum fill into a hit"
        if name.startswith("layer riser"):
            return "hit", "riser"
        if name.startswith("layer hook"):
            return "hit", "the song's hook on top"
        if name.startswith("layer stinger"):
            return "hit", "the song's own dramatic moment on top"
        m = re.match(r"insert (\d) bar (\w+)", name)
        what = {"hot": "big", "build": "build-up", "breakdown": "calm"}.get(m.group(2), m.group(2)) if m else ""
        return "hit", f"{m.group(1) if m else '1'} bar of its {what} part dropped in"
    if name.startswith("dj: "):
        m = re.match(r"dj: (.+) (\d+) bars", name)
        return "part", f"{_PARTS.get(m.group(1), m.group(1))} for {m.group(2)} bars" if m else name[4:]
    if name.startswith("drop "):
        m = re.match(r"drop ([+\-]?\d+)s/(\d+)s", name)
        return "part", f"melody taken out for {m.group(2)} s" if m else "melody taken out"
    role = to.get("role") or ""
    part = {"peak": "peak", "horde": "big part", "skirmish": "fight part", "build": "build-up", "bridge": "bridge",
            "explore": "calm part"}.get(role, role)
    if label == "jump point":
        return "jump", f"jump to {to.get('at', 0):.0f} s" + (f" ({part})" if part else "")
    if label == "own build/bridge":
        return "jump", ("into its own build-up" if "build-up" in name else "into its own bridge") + (f", then its {to.get('then')}" if to.get("then") else "")
    if label.startswith("in-song "):
        return "jump", f"blend to its {part or 'other part'} at {to.get('at', 0):.0f} s"
    if label == "land now":
        return "jump", "the running blend lands now"
    return "song", f"song change to {to.get('title') or 'another song'}" + (f" ({to.get('blend_s'):.0f} s blend)" if to.get("blend_s") else "")


# ── the moves of one decision, sorted by what they could do for a mark ──────────────────────────────────────
def _classify(c, m, st, GR, CN, meta) -> dict:
    """{"uses": [(mark kind, anchor clip time, tier)], "span": (first, last clip time it is heard changing), "long",
    "to": {...}} for one candidate; "uses" empty = no mark asks for this move."""
    name, segs, route, ct, kb, label = c[0], c[1], c[2], float(c[4]), c[5], c[6]
    npre = len(m["pre"])
    lay = [l for l in (route.get("layers") or []) if isinstance(l.get("t0"), (int, float))]
    a0 = segs[npre] if len(segs) > npre else None
    tj = float(a0["t1"]) if a0 is not None and a0["key"] == m["key"] and a0["t1"] < 1e3 else ct
    ends = [float(l["t1"]) for l in lay if float(l.get("t1", 1e9)) < 1e3]
    out = {"uses": [], "span": (min([tj, ct] + [float(l["t0"]) for l in lay]), max([ct] + ends)), "long": ct - tj >= LONG_S,
           "to": {}, "tj": tj}
    if name.endswith("stays)") or label == "keep":
        return out
    u = out["uses"]

    def off(stx, pos, unit):                               # how far from the song's beat / bar line (None: no grid known)
        arr = np.asarray(stx.get("beats" if unit == "beat" else "db", []), float) if stx else np.zeros(0)
        if len(arr) < 4:
            return None
        if unit == "beat":
            arr = np.sort(np.concatenate([arr, (arr[1:] + arr[:-1]) / 2]))      # the half-beats count for a hit
        return float(pos - arr[int(np.argmin(np.abs(arr - pos)))])
    here_pos = lambda x: float(m["pdec"]) + (float(x) - CN.DEC)
    if label == "layer":
        end = float(segs[-1]["t1"]) if segs and segs[-1]["t1"] < 1e3 else ct
        if name.startswith(("layer hit", "layer big hit")):
            u.append(("hit", ct, 0))
        elif name.startswith("layer fill"):
            u.append(("hit", end, 0))
        elif name.startswith("layer riser"):
            u.append(("build", end, 0))
        x_ = end if name.startswith(("layer fill", "layer riser")) else ct
        out["grid"] = ("bar" if name.startswith("layer riser") else "beat", off(st, here_pos(x_), "bar" if name.startswith("layer riser") else "beat"))
        out["gp"] = (m["key"], here_pos(x_), out["grid"][0])
        return out
    if label == "insert":
        if re.match(r"insert \d bar hot", name):
            u.append(("hit", ct, 0))
        out["grid"] = ("beat", off(st, here_pos(ct), "beat"))
        out["gp"] = (m["key"], here_pos(ct), "beat")
        return out
    if label == "stem remix":
        t0 = float(lay[0]["t0"]) if lay else ct
        t1 = float(lay[0]["t1"]) if lay else ct
        bars = int(name.rsplit(" ", 2)[-2]) if name.startswith("dj: ") and name.endswith(" bars") else 0
        if name.startswith(("dj: drums out", "dj: drums build")):
            u.append(("build", t1, 1))                     # the drums (or everything else) come back at the mark
        if name.startswith(("dj: melody only", "dj: music out", "dj: beat only", "drop ")) or (name.startswith("dj: drums out") and bars >= 4):
            u.append(("calm", t0, 1))
        out["grid"] = ("bar", max((off(st, here_pos(t0), "bar"), off(st, here_pos(t1), "bar")), key=lambda v: abs(v) if v is not None else -1))
        out["gp"] = (m["key"], here_pos(t0), "bar")
        out["gpk"] = {"build": (m["key"], here_pos(t1), "bar"), "calm": (m["key"], here_pos(t0), "bar")}
        out["parts"] = {"drums out": ["drums"], "melody only": ["drums", "bass"], "beat only": ["melody"], "drums build": ["melody", "bass"],
                        "music out": ["drums", "bass", "melody"]}.get(name[4:].rsplit(" ", 2)[0] if name.startswith("dj: ") else "", ["melody"])
        return out
    full = next((s for s in reversed(segs[npre:]) if s["key"] == kb and s["t1"] >= 1e3), None) if kb else None
    if full is None:
        return out
    land = float(full["at"]) + (ct - float(full["t0"])) * float(full.get("rate", 1.0))
    sb = GR.struct().get(kb)
    role = GR.role_at(sb, land + 0.05) if sb else ""
    out["to"] = {"key": kb, "at": round(land, 2), "role": role, "title": (meta.get(kb) or {}).get("title", "")[:60],
                 "blend_s": round(ct - tj, 1) if ct - tj >= 0.5 else 0}
    out["grid"] = ("bar", off(sb, land, "bar"))
    out["gp"] = (kb, land, "bar")
    if label in CN.SONG_CHANGE:
        u.append(("song", ct, 0))
        out["bigland"] = UP.get(role, 0) >= 2
        if UP.get(role, 0) >= 2 and st is not None and not any(UP.get(x[2], 0) >= 2 for x in st["sec"]):
            u.append(("drop", ct, 2))                      # the playing song has no big part: another song's
        return out
    if kb != m["key"] or sb is None:
        return out
    here = UP.get(GR.role_at(sb, m["pdec"]), 0)
    there = UP.get(role, 0)
    part = GR.part_at(sb, land + 0.05)
    at_start = part is not None and abs(land - float(part[0])) <= 1.0
    if label == "own build/bridge":
        ent = next((e for e in sb.get("entries", []) if abs(float(e[0]) - land) <= 1.0), None)
        if ent is not None and float(ent[1]) > land + 1.0:           # it lands on the build; the big part comes after it
            end = ct + (float(ent[1]) - land) / float(full.get("rate", 1.0))
            r2 = GR.role_at(sb, float(ent[1]) + 0.05)
            out["to"]["then"] = {"peak": "peak", "horde": "big part", "skirmish": "fight part"}.get(r2, r2 + " part")
            u.append(("build", end, 0))
            out["gpk"] = {"build": (kb, float(ent[1]), "bar"), "drop": (kb, float(ent[1]), "bar")}
            if UP.get(r2, 0) >= 2:
                u.append(("drop", end, 0))
        elif there >= 2:
            u.append(("drop", ct, 0))
        if there <= 1 and "bridge" in name and here >= 2:
            u.append(("calm", ct, there))
        return out
    if label == "jump point":                              # (a build-up is calmer than a fight part, but second choice)
        out["fixed"] = True                                # it leaves at one bar of the song: later it is gone, not closer
        if there >= 2 and at_start:
            u.append(("drop", ct, 0))
        if there <= 1 and here > there:
            u.append(("calm", ct, there))
        return out
    if label.startswith("in-song "):
        if "] hot -> " in name and there >= 2:
            u.append(("drop", ct, 0))
        if "] calm -> " in name and there <= 1:
            u.append(("calm", ct, there))
    return out


KNAME = {"hit": "hit", "drop": "drop", "build": "build-up", "calm": "calm-down", "song": "song-change"}
_WHY_NONE = {"hit": "this song had no hit, fill or big part it could drop in here",
             "drop": "no jump or blend onto the start of a big part was on offer in this song here",
             "build": "this song had no build-up, riser or drums-out move on offer here",
             "calm": "no move to a calmer part was on offer here",
             "song": "no song change that could be blended was on offer here"}


class _Plan:
    """The orders (marks), the stored decisions to replay, and everything that is written to the trace."""

    def __init__(self, orders, seed, reseed, rerolls, prev, lock_until, a_from):
        self.orders = [dict(o, state="pending", seen=0, blocked=0, offered=0, refused=0, closest=None) for o in orders]
        self.holds, self.actions, self.vol, self.fallbacks, self._now = [], [], None, {}, 0.0
        self.raw = []                                      # the player's own loudness, the last 1.5 s (before self.g)
        self.g = 1.0                                       # the audition's own level on top of the player (1 = untouched)
        self._pk, self._act_t, self.nat = None, None, -1e9
        self.track, self.lane = [], []                     # (director time, song key, song position) / the timeline lanes
        self.moves = []
        self._resolve()
        self.seed, self.reseed, self.rerolls = int(seed), sorted(reseed), dict(rerolls)
        self.prev = prev or {}
        self.stored = {round(float(x["t"]), 2): x for x in (self.prev.get("decisions") or [])}
        self.order_t = sorted(self.stored)
        self.lock_until = lock_until                       # replay stored decisions before this game time
        self.lock = {"kept_until": None, "broken_at": None, "why": None, "replayed": 0}
        self.a_from = a_from
        self.decisions, self.songs, self.results = [], [], {}
        self.cur, self.mask, self.hit, self.extra_at = None, None, None, None
        self.d = None
        self._seen_t = set()
        self.vetoes = []
        self.prev_fb = dict(self.prev.get("fallbacks") or {})

    def _resolve(self):
        """Before anything plays: how the stretches and the marks inside / beside them fit together, and which marks
        are one move (a song change and a drop at the same instant)."""
        pts = [o for o in self.orders if o["kind"] not in SPANS]
        for s_ in pts:
            if s_["kind"] == "song":
                dr = next((o for o in pts if o["kind"] == "drop" and abs(o["t"] - s_["t"]) <= 1.5 and "with" not in o), None)
                if dr is not None:
                    s_["with"], dr["with"] = dr["id"], s_["id"]
        for S in self.orders:
            if S["kind"] == "keep":
                self.holds.append([S["t"] - 0.5, S["t_end"], S])
                continue
            if S["kind"] != "nothing":
                continue
            S["end"], S["back"], S["phase"] = S["t_end"], "fade", 0
            before = [o["t"] for o in pts if o["t"] < S["t"] and o["kind"] != "calm"]
            S["from"] = max(S["t"] - LEAD_S, max(before) + 1.5) if before else S["t"] - LEAD_S
            S["from"] = min(S["from"], S["t"] - 2.0)
            pre = [o for o in pts if o["kind"] == "calm" and S["t"] - 15.0 <= o["t"] <= S["t"] and o["state"] == "pending"]
            if pre:                                        # the calm-down that leads into the silence
                c = pre[-1]
                S["from"] = min(S["from"], c["t"] - 1.0)
                S["calm_at"] = c["t"]
                c["state"], c["absorbed"] = "absorbed", ("into", S)
            inner = [o for o in pts if o["state"] == "pending" and S["t"] < o["t"] <= S["t_end"] + (6.0 if o["kind"] == "calm" else 0.0)]
            if inner:                                      # the first mark inside: HOW the music comes back, at the end
                # 2026-12-18 user: "No music means no music." The silence always lasts to the stretch's end; a mark
                # inside it never brings the music back early, it only sets the way back in (and is answered there).
                M = inner[0]
                S["back"] = {"calm": "calm", "hit": "slam", "drop": "slam", "build": "rise"}.get(M["kind"], S.get("back"))
                for o in inner:
                    if o["kind"] in SPANS:
                        continue
                    o["state"], o["absorbed"] = "absorbed", ("out", S)
                S["cut_by"] = M["kind"]
            self.holds.append([S["from"] - 1.0, S["end"] + (7.0 if S["back"] == "rise" else 3.0), S])

    # ── which seed draws the move list of the decision at `now` ──
    def rng(self, now):
        s = self.seed
        for t, sd in self.reseed:
            if now >= t:
                s = sd
        return random.Random(f"{s}|{now:.2f}")

    def locked(self, now) -> bool:
        return self.lock_until is not None and now < self.lock_until and self.lock["broken_at"] is None

    def _break(self, now, why):
        if self.lock["broken_at"] is None and self.lock_until is not None:
            self.lock.update(broken_at=round(now, 2), why=why)

    # ── should the director be asked at this step although its 2 s are not up? ──
    def want(self, now, last_dec) -> bool:
        if self.locked(now):
            st = self.stored.get(round(now, 2))
            return bool(st and st.get("forced", st.get("extra")))
        hn = now + LAG_S
        for o in self.orders:
            if o["state"] != "pending" or o["kind"] in SPANS:
                continue
            if o["t"] - OPEN[o["kind"]] <= hn <= o["t"] + ACC[o["kind"]]:
                every = MOVE_EVERY if o["kind"] != "hit" else HIT_EVERY if hn >= o["t"] - HIT_FINE_S else None
                if every is not None and now - last_dec >= every - 1e-6:
                    return True
        return False

    def in_nothing(self, hn):
        """The stretch (no music / leave as it is) or fallback hold this heard time falls in: nothing else moves there."""
        h = next((h for h in self.holds if h[0] <= hn <= h[1]), None)
        return None if h is None else h[2]

    @staticmethod
    def _parts(pl) -> bool:
        c = getattr(pl, "_current", None)                  # (inside a built blend the song's parts cannot be turned)
        return c is not None and getattr(c, "rhythm", None) is not None and not getattr(c, "built", False)

    def _bar(self, d):
        db = getattr(d, "_db", None) or []
        bar = float(np.median(np.diff(db))) if len(db) > 8 else 2.0
        return min(4.0, max(1.2, bar))

    def _grid(self, d, pl):
        """(key, structure, position) of the song that is playing, or None."""
        from .nn import gpu_routes as GR
        c, tr = getattr(pl, "_current", None), pl.now_playing()
        if c is None or tr is None:
            return None
        if self._pk is None:
            self._pk = {t_.path: k for k, t_ in d._keys().items()}
        key = self._pk.get(tr.path)
        st = GR.struct().get(key) if key is not None else None
        return None if st is None else (key, st, c.pos / float(pl.SR))

    def _do(self, pl, d, what, level, secs):
        if what == "clear":
            d._sched, d._ride = [], None
            with pl._lock:
                if getattr(pl, "_levels", None) is not None:   # a half-played level move must not come back in
                    pl._levels = None
        elif what == "open":                               # every part of the song back in
            pl.set_layer(1.0, 0.02)
            pl.set_melody(1.0, 0.02)
            if hasattr(pl, "set_drums"):
                pl.set_drums(1.0, 0.02)
        elif what == "cue":                                # level = (track, start in the song, crossfade s)
            from .cue import Cue
            tr_b, start, fade = level
            pl.play(Cue(tr_b, max(0.0, float(start)), float(fade), 0.0, "net:mark_move", style="blend"))
            d._last_move, d._busy_until = self._now, self._now + float(fade) + float(secs)
        elif what == "vol":
            t0 = self._act_t if self._act_t is not None else self._now
            shape = "s"
            if isinstance(level, tuple):                   # ("slow", level): a long fade-in that stays low, then rises
                shape, level = level
            self.vol = [t0, t0 + max(0.02, secs), float(self.g), float(level), shape]

    def gain(self, t):
        """The audition's own level at director time t (the render asks every 10 ms)."""
        if self.vol is not None:
            t0, t1, v0, v1, shape = self.vol
            x = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
            # "slow": loudness rises evenly (amplitude ~ x^2.5: -15 dB halfway), so it creeps in instead of jumping
            self.g = v0 + (v1 - v0) * (x ** 2.5 if shape == "slow" else 3 * x * x - 2 * x * x * x)
            if x >= 1.0:
                self.vol = None
        return self.g

    def direct(self, now, d, pl):
        """Every step, before the audio: the "no music" stretches, the fallbacks, the audition's own level moves."""
        self._now, self._act_t = now, None
        G = self._grid(d, pl)
        self.track.append((now, G[0] if G else None, G[2] if G else 0.0))
        self._stretch(now, d, pl)
        if pl.now_playing() is not None:
            self._fallback(now, d, pl)
        while self.actions and self.actions[0][0] <= now + STEP - 1e-6:
            t, what, level, secs, mv = self.actions.pop(0)
            if now - t > 30.0:                             # from before the stretch that is played
                continue
            self._act_t = max(t, now)
            self._do(pl, d, what, level, secs)
            if mv is not None:
                self.moves.append(dict(mv, decided=round(now, 2)))
        self._act_t = None

    def sample(self, now, pl, rms):
        """Twice a second, for the page: how loud it was, which of drums / bass / melody were in, which part played."""
        from .nn import gpu_routes as GR
        c = getattr(pl, "_current", None)
        tk = self.track[-1] if self.track else (now, None, 0.0)
        role, en = "", None
        if tk[1] is not None:
            st = GR.struct().get(tk[1])
            role = GR.role_at(st, tk[2]) if st else ""
            pa = GR.part_at(st, tk[2]) if st else None
            en = float(pa[3]) if pa is not None and len(pa) > 3 else None
        lev = (1.0, 1.0, 1.0)
        if c is not None and getattr(c, "rhythm", None) is not None and not getattr(c, "built", False):
            lev = (float(c.mel), float(c.layer), float(c.layer) * float(getattr(c, "dr", 1.0)))
        g = float(self.g)
        self.lane.append([round(now + LAG_S, 2), round(float(rms), 4), round(lev[0] * g, 2), round(lev[1] * g, 2), round(lev[2] * g, 2),
                          role, None if en is None else round(en, 3), tk[1]])

    # ── a "no music" stretch: a musical way out, silence, a musical way back in ──
    def _stretch(self, now, d, pl):
        for S in self.orders:
            if S["kind"] != "nothing" or S.get("phase") is None or S["phase"] >= 2:
                continue
            if S["phase"] == 0 and now >= S["from"] - LAG_S - 1e-6:
                S["phase"] = 1
                if now > S["t_end"] - LAG_S or self.a_from is not None and S["t"] < self.a_from:
                    S["phase"] = 2                          # outside the stretch that is played
                    continue
                self._exit(S, now, d, pl)
            lead = 0.35
            if S["phase"] == 1 and now >= S["end"] - LAG_S - lead - 1e-6:
                S["phase"] = 2
                if "exit" in S:
                    self._entry(S, now, d, pl)

    def _exit(self, S, now, d, pl):
        from .nn import gpu_routes as GR
        T = S["t"] - LAG_S                                  # the stretch's start on the director's clock
        lead = T - now
        G = self._grid(d, pl)
        tr = pl.now_playing()
        busy = bool(pl.busy() or now < d._busy_until)
        self._do(pl, d, "clear", 0, 0)
        ex, why_not = None, []
        mv = {"kind": "jump", "by": "mark", "mark": S["id"], "what": "out"}
        quiet = len(self.raw) >= 10 and float(np.mean(self.raw)) < QUIET
        if tr is None or quiet:
            ex = {"tier": "-", "name": "already silent", "text": "nothing was playing when the stretch came", "stop": round(now + LAG_S, 2)}
            self.actions.append([now, "vol", 0.0, 0.3, None])
        # (a) the song's own ending, timed to finish where the stretch starts
        if ex is None and G is not None and not busy and lead >= 5.0:
            key, st, pos = G
            try:
                data = pl._decode(tr.path)
                n, sr = len(data), int(pl.SR)
                tail = np.abs(data[max(0, n - 40 * sr):]).max(axis=1)
                idx = np.nonzero(tail > 0.01)[0]
                L = (max(0, n - 40 * sr) + int(idx[-1])) / sr if len(idx) else None
            except Exception:
                L = None
            dbs = np.asarray(st.get("db", []), float)
            if L is None or len(dbs) < 8:
                why_not.append("the song's ending could not be read" if L is None else "this song has no bar grid")
            elif L - pos <= lead + 1.0:
                if L - pos > 0.3:                           # it is already in its ending: it plays out
                    end = now + (L - pos) + LAG_S
                    ex = {"tier": "a", "name": "the song's own ending", "stop": round(end, 2), "grid": None,
                          "text": f"the song plays out its own ending ({L - pos:.1f} s), ending {abs(S['t'] - end):.1f} s {'before' if end <= S['t'] else 'after'} the stretch begins"}
                    mv.update(t=round(end, 2), start=round(now + LAG_S, 2), text="the song plays out its own ending", kind="part")
            else:
                best = None
                for bc in dbs[(dbs >= pos + 2.2) & (dbs <= pos + lead - 3.0)]:      # leave on a bar line of where it is...
                    for bt in dbs[(dbs <= L - 4.0) & (dbs >= L - 16.0)]:           # ...onto a bar line of its ending
                        e = (bc - pos) + (L - bt) - lead
                        if best is None or abs(e) < abs(best[0]) - 1e-9:
                            best = (float(e), float(bc), float(bt))
                if best is None or abs(best[0]) > 1.0:
                    why_not.append("no bar of the song's ending fits the time left")
                else:
                    e, bc, bt = best
                    F = float(min(2.0, max(0.5, np.median(np.diff(dbs)))))        # a bar-long crossfade, bar on bar
                    self.actions.append([now + (bc - pos) - F, "cue", (tr, bt - F, F), L - bt + 2.0, None])
                    end = now + (bc - pos) + (L - bt) + LAG_S
                    ex = {"tier": "a", "name": "the song's own ending", "stop": round(end, 2), "jump": round(now + (bc - pos) + LAG_S, 2),
                          "text": f"on a bar line it moves to the last {L - bt:.1f} s of the song, which ends by itself {abs(e):.1f} s {'before' if e <= 0 else 'after'} the stretch begins"}
                    mv.update(t=round(end, 2), start=round(now + (bc - pos) - F + LAG_S, 2), text=f"to its own ending (the last {L - bt:.1f} s)", land=round(now + (bc - pos) + LAG_S, 2),
                              gp=[key, round(bt, 3), "bar"])
        elif ex is None:
            why_not.append("a blend was still playing" if busy else "there was too little time before the stretch" if lead < 5.0 else "the song's structure is not known")
        # (b) the music-out move: it stops on a bar line, drums then bass taken out in the bars before if it is intense
        if ex is None and G is not None and self._parts(pl):
            key, st, pos = G
            dbs = np.asarray(st.get("db", []), float)
            pT = pos + lead
            ok = dbs[(dbs > pos + 0.3)]
            if len(ok):
                j = int(np.argmin(np.abs(ok - pT)))
                b0 = float(ok[j])
                intense = UP.get(GR.role_at(st, pos), 0) >= 2 or "calm_at" in S
                pts, said = [], ""
                if intense and j >= 2:
                    k4 = max(0, j - 4)
                    pts = [(float(ok[k4]), 1.0, 1.0, 0.0, 0.1), (float(ok[j - 2]), 1.0, 0.0, 0.0, 0.1)]
                    said = f", drums taken out {j - k4} bars before, bass 2 bars before"
                pts.append((b0, 0.0, 0.0, 0.0, 0.08))
                pl.schedule_levels(pts)
                stop = now + (b0 - pos)
                self.actions.append([stop + 0.25, "vol", 0.0, 0.3, None])
                ex = {"tier": "b", "name": "music out on a bar line", "stop": round(stop + LAG_S, 2),
                      "text": f"it stops on a bar line {abs(stop - T):.1f} s {'before' if stop <= T else 'after'} the stretch begins{said} (the net's music-out move, placed by the audition)"}
                mv.update(t=round(stop + LAG_S, 2), start=round(now + (pts[0][0] - pos) + LAG_S, 2), text="music out on a bar line" + said, kind="part",
                          parts=["drums", "bass", "melody"], gp=[key, round(b0, 3), "bar"])
            else:
                why_not.append("this song has no bar grid")
        elif ex is None:
            why_not.append("its drums / bass / melody could not be turned here")
        # (c) the plain fade, the last resort
        if ex is None:
            stop = T
            if G is not None:
                dbs = np.asarray(G[1].get("db", []), float)
                ok = dbs[dbs > G[2] + 1.0]
                if len(ok):                                 # at least it ends on a bar line
                    stop = now + (float(ok[int(np.argmin(np.abs(ok - (G[2] + lead))))]) - G[2])
            f0 = max(now, stop - FADE_OUT_S)
            self.actions.append([f0, "vol", 0.0, max(0.3, stop - f0), None])
            ex = {"tier": "c", "name": "plain fade (fallback)", "stop": round(stop + LAG_S, 2),
                  "text": f"plain {stop - f0:.1f} s fade-out, the fallback ({'; '.join(why_not)})"}
            mv.update(t=round(stop + LAG_S, 2), start=round(f0 + LAG_S, 2), text="plain fade-out (fallback)", kind="part", fallback=True)
        if ex["tier"] == "a":                               # whatever is left of a tail goes quickly once the stretch has begun
            self.actions.append([max(T, ex["stop"] - LAG_S) + 0.15, "vol", 0.0, 0.5, None])
        ex["why_not"] = why_not
        S["exit"], S["fade"] = ex, mv.get("start", round(now + LAG_S, 2))
        if "t" in mv:
            self.moves.append(dict(mv, decided=round(now, 2)))
        self.actions.sort(key=lambda x: x[0])

    def _entry(self, S, now, d, pl):
        from .nn import gpu_routes as GR
        E = S["end"] - LAG_S
        back = S["back"]
        rng = random.Random(f"{self.seed}|{S['id']}|back")
        G = self._grid(d, pl)
        own = G[0] if G is not None else None
        ended = S["exit"]["tier"] in ("a", "-") or own is None
        keys = sorted(k for k in d._keys() if k in GR.struct())
        others = [keys[i] for i in rng.sample(range(len(keys)), min(10, len(keys))) if keys[i] != own]
        up = {"calm": False, "slam": True, "rise": True}.get(back)
        kb = at_b = None
        if back in ("fade", "calm"):
            # 2026-12-18 user: after a no-music stretch, no song fading in over a bar straight into its middle. A song
            # starts afresh at its introduction (or a build-up), faded in slowly up to its next big part.
            nxt = min([o["t"] for o in self.orders if o is not S and o["t"] > S["end"] + 0.5] or [1e9])
            got = self._fresh_start(others if others else ([own] if own else []), nxt - S["end"])
            if got is not None:
                kb, at_b, secs, major = got
                tr_b = d._track(kb)
                self._do(pl, d, "clear", 0, 0)
                self._do(pl, d, "open", 0, 0)
                self.actions.append([E - 0.05, "cue", (tr_b, at_b, 0.05), secs + 4.0, None])
                self.actions.append([E, "vol", ("slow", 1.0), secs, None])
                land = S["end"] + secs
                for h in self.holds:                        # nothing else moves while it fades in
                    if h[2] is S:
                        h[1] = max(h[1], land)
                role = ROLE.get(GR.role_at(GR.struct()[kb], at_b + 0.05), "") or "next part"
                what = "introduction" if at_b < 1.0 or role == "calm part" else role
                how = f"{tr_b.title} starts afresh at its {what}, fading in slowly over {secs:.0f} s" + \
                      (f" up to its {major}" if major else "")
                S["entry"] = {"tier": "a", "name": "a song from its start, slow fade-in", "text": how + " (the song was drawn by the audition, not chosen by the net)",
                              "land": round(land, 2), "song": tr_b.title, "role": role}
                mv = {"kind": "song", "by": "mark", "mark": S["id"], "what": "in", "start": round(S["end"], 2), "t": round(land, 2),
                      "text": how, "to": tr_b.title, "gp": [kb, round(at_b, 3), "bar"]}
                self.moves.append(dict(mv, decided=round(now, 2)))
                self.actions.sort(key=lambda x: x[0])
                return
        for k in (others if ended or S.get("cut_by") == "song" else [own] + others):   # a song-change mark inside: a new song
            st = GR.struct()[k]
            if back == "fade" and k != own:                 # another song: from where it begins
                real = [s_ for s_ in st["sec"] if s_[2] != "skip" and s_[1] - s_[0] >= 4]
                at = float(real[0][0]) if real else None
            else:
                at = GR.landing(k, rng, up=up)
            if at is not None:
                dbs = np.asarray(st.get("db", []), float)
                if len(dbs):                                # a part begins on a bar line
                    at = float(dbs[int(np.argmin(np.abs(dbs - at)))])
                kb, at_b = k, float(at)
                break
        secs = {"calm": FADE_IN_S, "slam": 0.03, "rise": 6.0}.get(back, 0.3)
        mv = {"kind": "part", "by": "mark", "mark": S["id"], "what": "in", "start": round(S["end"], 2)}
        self._do(pl, d, "clear", 0, 0)
        self._do(pl, d, "open", 0, 0)
        if kb is None:
            self.actions.append([E, "vol", 1.0, max(secs, FADE_IN_S), None])
            S["entry"] = {"tier": "c", "name": "plain fade-in (fallback)", "text": "plain fade back in, the fallback (no part of a song with a known structure to start from)",
                          "land": round(S["end"] + max(secs, FADE_IN_S), 2)}
            mv.update(t=S["entry"]["land"], text="plain fade back in (fallback)", fallback=True)
        else:
            tr_b = d._track(kb)
            pre = min(at_b, 6.0 if back == "rise" else 0.3)
            role = ROLE.get(GR.role_at(GR.struct()[kb], at_b + 0.05), "") or "next part"
            self.actions.append([E + (6.0 if back == "rise" else 0.0) - pre - 0.05, "cue", (tr_b, at_b - pre, 0.3), pre + 2.0, None])
            self.actions.append([E if back != "slam" else E - 0.03, "vol", 1.0, secs, None])
            land = S["end"] + (6.0 if back == "rise" else 0.0)
            who = "it" if kb == own else tr_b.title
            how = {"calm": f"{who} comes back in calm, at the start of its {role}", "slam": f"{who} slams back in on the first bar of its {role}",
                   "rise": f"{who} rises over 6 s into the first bar of its {role}"}.get(back, f"{who} comes back in on the first bar of its {role}")
            S["entry"] = {"tier": "a", "name": "a part from its first bar", "text": how + ("" if kb == own else " (the song was drawn by the audition, not chosen by the net)"),
                          "land": round(land, 2), "song": tr_b.title, "role": role}
            mv.update(t=round(land, 2), text=how, kind="jump" if kb == own else "song", to=tr_b.title, gp=[kb, round(at_b, 3), "bar"])
        self.moves.append(dict(mv, decided=round(now, 2)))
        self.actions.sort(key=lambda x: x[0])

    @staticmethod
    def _fresh_start(keys, room):
        """(song key, where it starts, fade-in seconds, the big part it fades up to) for coming back after a no-music
        stretch: the first song of `keys` with an introduction (its first real part, a calm one or a build-up) or else
        a build-up, faded in over the time to its next big part (FRESH_MIN_S..FRESH_MAX_S, and done before the next
        mark, `room` seconds away)."""
        from .nn import gpu_routes as GR
        for k in keys:
            st = GR.struct().get(k)
            if not st:
                continue
            real = [s_ for s_ in st["sec"] if s_[2] != "skip" and s_[1] - s_[0] >= 4]
            if not real:
                continue
            first = real[0]
            if UP.get(first[2], 0) <= 1:
                start = 0.0 if first[0] < 2.0 else float(first[0])           # the very beginning of the song
            else:
                bu = next((s_ for s_ in real if s_[2] == "build"), None)
                if bu is None:
                    continue
                start = float(bu[0])
            big = next((s_ for s_ in real if s_[0] > start + 4.0 and UP.get(s_[2], 0) >= 2), None)
            to = float(big[0]) if big else next((float(s_[1]) for s_ in real if s_[1] > start + 4.0), start + FRESH_MAX_S)
            secs = min(FRESH_MAX_S, max(FRESH_MIN_S, to - start), max(2.5, room - 1.0))
            return k, start, float(secs), (ROLE.get(big[2], "") if big else "")
        return None

    # ── a mark no move of the right kind could carry out: on the levels, on the song's beat / bar grid ──
    def _fallback(self, now, d, pl):
        from .nn import gpu_routes as GR
        for o in self.orders:
            if o["state"] != "pending" or o["kind"] in SPANS:
                continue
            T, kind = o["t"] - LAG_S, o["kind"]             # the mark on the director's clock
            if now < T - 30.0 or now > T + 60.0:
                continue
            bar = self._bar(d)
            beat = bar / 4.0
            G = self._grid(d, pl)
            on, pos, beats, dbs = False, 0.0, None, None
            Tb = TB = T
            if G is not None:
                pos = G[2]
                beats, dbs = np.asarray(G[1].get("beats", []), float), np.asarray(G[1].get("db", []), float)
                pT = pos + (T - now)
                if len(beats) > 8 and len(dbs) > 4 and beats[0] - 1.0 <= pT <= beats[-1] + 1.0:
                    on = True
                    i, j = int(np.argmin(np.abs(beats - pT))), int(np.argmin(np.abs(dbs - pT)))
                    beat = float(np.median(np.diff(beats[max(0, i - 4):i + 5])))
                    bar = float(np.median(np.diff(dbs[max(0, j - 2):j + 3])))
                    Tb, TB = now + (float(beats[i]) - pos), now + (float(dbs[j]) - pos)
            var = None
            quiet = len(self.raw) >= 10 and float(np.mean(self.raw)) < QUIET
            lead = {"hit": beat, "drop": bar, "build": min(2 * bar, 6.5) if 2 * bar <= 6.5 else bar, "calm": 0.0}.get(kind, 0.0)
            at0 = (Tb if kind == "hit" else TB) - lead - 0.15  # when its fallback has to be set going
            if self.locked(now):                           # replay: only what the stored trace did, when it did it
                fb = self.prev_fb.get(o["id"])
                if fb is not None and now >= fb["at"] - 1e-6:
                    var = fb["var"]
            elif quiet and kind != "song":                 # the song has run out: no level move could be heard
                free_ = not pl.busy() and now >= d._busy_until
                if kind == "calm":
                    var = "quiet" if now >= T else None
                elif now >= T - (6.0 if kind == "build" else 0.3) and (free_ or now >= T + 3.0):
                    var = "start"
            elif kind == "hit":
                if now >= at0 and now < at0 + 0.4 and (o["offered"] == 0 or FB_ONLY):
                    var = "cut"
                elif now >= Tb + 0.1:
                    var = "cut late"
            elif kind == "drop" and now >= at0:
                var = "full"
            elif kind == "build" and now >= at0:
                var = "drums"
            elif kind == "calm" and now >= at0:
                var = "ease"
            elif kind == "song":
                if now >= T - 9.0 and not FB_ONLY:
                    o["any"] = True                        # any song change on offer now, the closest landing
                if now >= T - 6.0 and not pl.busy() and now >= d._busy_until:
                    var = "plain"
            if var is None:
                continue
            parts = self._parts(pl)
            land, text, mkind, pts, vols, hold, gp = o["t"], "", "part", [], [], 0.5, None
            nxt = lambda arr, p: float(arr[arr > p][0]) if arr is not None and len(arr) and np.any(arr > p) else None
            prv = lambda arr, p, n=1: float(arr[arr < p - 0.05][-n]) if arr is not None and np.sum(arr < p - 0.05) >= n else None
            if var == "quiet":
                land, text = now + LAG_S, "the music was already silent here (the song had run out), so there was nothing to calm down"
            elif var in ("start", "plain"):                # music from silence onto the mark / a plain crossfade to another song
                cur_tr = pl.now_playing()
                rng = random.Random(f"{self.seed}|{o['id']}|{var}")
                keys = sorted(k for k in d._keys() if k in GR.struct())
                own = [k for k in keys if cur_tr is not None and d._track(k).path == cur_tr.path]
                order = [keys[i] for i in rng.sample(range(len(keys)), min(8, len(keys)))]
                order = (own + order) if var == "start" else [k for k in order if k not in own]
                kb, at_b = None, None
                for k in order:
                    at_b = GR.landing(k, rng, up=True if var == "start" else None)
                    if at_b is not None:
                        db_b = np.asarray(GR.struct()[k].get("db", []), float)
                        if len(db_b):                      # it lands on a bar line of the song that comes in
                            at_b = float(db_b[int(np.argmin(np.abs(db_b - at_b)))])
                        kb = k
                        break
                if kb is None:
                    continue
                tr_b = d._track(kb)
                secs = 6.0 if var == "plain" else max(0.3, min(6.0, T - now)) if kind == "build" else 0.3
                secs = min(secs, max(0.3, float(at_b)))
                self._act_t = now
                self._do(pl, d, "cue", (tr_b, float(at_b) - secs, secs), 2.0)
                land = now + secs + LAG_S
                gp = [kb, round(float(at_b), 3), "bar"]
                same = cur_tr is not None and tr_b.path == cur_tr.path
                mkind = "jump" if same else "song"
                text = f"plain 6 s crossfade to {tr_b.title}, landing on a bar line of it" if var == "plain" else \
                    ("the music had run out here, so " + ("its" if same else f"{tr_b.title}'s") + " big part "
                     + ("fades up into your mark" if kind == "build" else "comes in on your mark"))
                hold = 1.0
            elif not on:                                   # no beat grid for this song: at the mark's own instant
                at = max(T, now + (beat if kind == "hit" else 0.3))
                land = at + LAG_S
                lv = {"hit": 0.35, "drop": 0.4, "build": 0.5, "calm": 0.45}[kind]
                if kind == "calm":
                    vols = [(now, lv, EASE_S), (now + HOLD_S, 1.0, EASE_S)]
                    land, hold = now + LAG_S, HOLD_S + EASE_S
                else:
                    vols = [(now, lv, 0.05), (at, 1.0, 0.03)]
                text = {"hit": "the music ducked for a beat, back on your mark", "drop": "the music held back, full again on your mark",
                        "build": "the music held back, rising into your mark", "calm": "the whole music eased down"}[kind] + " (this song has no beat grid)"
                pos, parts = now, False                    # (the times above are the director's own)
            elif kind == "hit":
                pb = pos + (Tb - now)
                if var != "cut" or pb - beat < pos + 0.07:
                    pb = nxt(beats, max(pb + 0.05, pos + 0.3)) or pb
                ps = max(prv(beats, pb) or pb - beat, pos + 0.07)
                pts = [(ps, 1.0, 0.0, 1.0, 0.03), (pb, 1.0, 1.0, 1.0, 0.02)]
                vols = [(ps, 0.35, 0.04), (pb, 1.0, 0.02)]
                land = now + (pb - pos) + LAG_S
                gp = [G[0], round(pb, 3), "beat"]
                text = ("drums and bass cut for a beat, slamming back in on the beat" if parts else "the music ducked for a beat, slamming back in on the beat") \
                    + ("" if var == "cut" else " after your mark")
            elif kind == "drop":
                pB = pos + (TB - now)
                if pB < pos + 0.5:
                    pB = nxt(dbs, pos + 0.5) or pB
                ps = max(prv(dbs, pB) or pB - bar, pos + 0.07)
                pts = [(ps, 1.0, 0.0, 1.0, 0.25), (pB, 1.0, 1.0, 1.0, 0.02)]
                vols = [(ps, 0.4, 0.3), (pB, 1.0, 0.03)]
                land = now + (pB - pos) + LAG_S
                gp = [G[0], round(pB, 3), "bar"]
                text = ("drums and bass held back for a bar" if parts else "the music held back for a bar") + ", everything back to full on the bar line"
            elif kind == "build":
                pB = pos + (TB - now)
                if pB < pos + 0.8:
                    pB = nxt(dbs, pos + 0.8) or pB
                ps = prv(dbs, pB, 2 if 2 * bar <= 6.5 else 1) or pB - bar
                ps = max(ps, pos + 0.07)
                pts = [(ps, 1.0, 1.0, 0.0, 0.05), (pB, 1.0, 1.0, 1.0, 0.02)]
                vols = [(ps, 0.5, 0.3), (ps + 0.4, 1.0, max(0.5, pB - ps - 0.4))]
                land = now + (pB - pos) + LAG_S
                gp = [G[0], round(pB, 3), "bar"]
                text = (f"drums taken out for the {(pB - ps) / bar:.0f} bars before, back in on the bar line" if parts
                        else "the level drops and rises into the bar line")
            else:                                          # calm
                pB = pos + (TB - now)
                if pB < pos + 0.07:
                    pB = nxt(dbs, pos + 0.07) or pos + 0.07
                p2 = nxt(dbs, pB + HOLD_S - 0.5 * bar) or pB + HOLD_S
                pts = [(pB, 1.0, 0.0, 1.0, EASE_S), (p2, 1.0, 1.0, 1.0, EASE_S)]
                vols = [(pB, 0.45, EASE_S), (p2, 1.0, EASE_S)]
                land = now + (pB - pos) + LAG_S
                gp = [G[0], round(pB, 3), "bar"]
                hold = (p2 - pB) + EASE_S
                text = (f"drums and bass eased out over {EASE_S:.0f} s from the bar line" if parts else f"the whole music eased down over {EASE_S:.0f} s from the bar line") \
                    + f" (back after {p2 - pB:.0f} s)"
            if pts or vols:
                if parts and pts:
                    self._do(pl, d, "clear", 0, 0)
                    pl.schedule_levels(pts)                # on the song's own clock: the audio reaches the bar, then it changes
                else:
                    self.actions = [x for x in self.actions if not (x[4] is None and x[1] == "vol" and x[0] <= land - LAG_S + 0.05)]
                    for pt, lv, sec in vols:
                        self.actions.append([now + (pt - pos), "vol", lv, sec, None])
                    self.actions.sort(key=lambda x: x[0])
            self.holds.append([now + LAG_S - 0.2, land + hold, o])
            o["state"] = "done"
            self.fallbacks[o["id"]] = {"at": round(now, 2), "var": var}
            first = min([now + (x[0] - pos) for x in (pts if parts and pts else vols)] or [now])
            mv = {"t": round(land, 2), "start": round(first + LAG_S, 2), "decided": round(now, 2),
                  "kind": "song" if kind == "song" else mkind, "text": text, "by": "mark", "mark": o["id"], "fallback": True}
            if gp is not None:
                mv["gp"] = gp
            if parts and pts:
                mv["parts"] = {"hit": ["drums", "bass"], "drop": ["drums", "bass"], "build": ["drums"], "calm": ["drums", "bass"]}.get(kind, [])
            self.moves.append(mv)
            why = self._why(o)
            if self.locked(now):                           # replay: the reason found when it was first played
                why = ((self.prev.get("results") or {}).get(o["id"]) or {}).get("why") or why
            self.results[o["id"]] = {"status": "done", "kind": kind, "t": o["t"], "decided": round(now, 2), "name": "fallback: " + var,
                                     "text": "fallback: " + text, "fallback": True, "tier": "fallback", "why": why, "warn": var == "quiet",
                                     "move_kind": mv["kind"], "land": mv["t"], "err": round(mv["t"] - o["t"], 2),
                                     "attempt": f"{now:.2f}|fallback {var}", "rank": 0, "of": 1, "note": "",
                                     "tried": {"name": "fallback: " + var, "kind": mv["kind"], "text": text, "fallback": True,
                                               "parts": bool(parts), "why": why}}

    # ── hooks on the director (set in _hook) ──
    def moment(self, now):
        st = self.stored.get(round(now, 2)) if self.locked(now) else None
        if self.locked(now) and st is None:
            self._break(now, "the director decided at a moment the stored trace has no decision for")
        forced = bool(self.extra_at is not None and abs(self.extra_at - now) < 1e-6)
        natural = now - self.nat >= 2.0 - 1e-6             # the director's own pace (NetDirector.EVERY): here it is free
        if natural:
            self.nat = now
        self.cur = {"t": now, "stored": st, "sg": None, "ride": True, "extra": forced and not natural, "forced": forced}
        self.d._rng = self.rng(now)

    def stems(self, orig, top, rhythm, now=None, drums=None, bass=None, at=None):
        cur = self.cur or {}
        st = cur.get("stored")
        if st is not None:                                 # replay: the levels it set then
            sg = st.get("sg")
            if sg is None:
                cur["ride"] = False
                return None
            top, drums, bass = sg
            rhythm = (drums + bass) / 2
        elif self.in_nothing((now if now is not None else cur.get("t", 0.0)) + LAG_S) is not None:
            cur["ride"] = False                            # "nothing should happen": the levels stay as they are
            return None
        cur["sg"] = [float(top), float(drums if drums is not None else rhythm), float(bass if bass is not None else rhythm)]
        return orig(top, rhythm, now, drums=drums, bass=bass, at=at)

    def free(self, orig, m, cands, sc, now, position, stems_only, _tr, _nm, _kd, meta):
        from .nn import conductor_net as CN, gpu_routes as GR
        d = self.d
        cur = self.cur if self.cur is not None and abs(self.cur["t"] - now) < 1e-6 else {"t": now, "stored": None, "sg": None, "extra": False}
        sc = np.asarray(sc, np.float64)
        hn = now + LAG_S
        stored = cur.get("stored")
        n_own = len(cands)
        near = any(o["state"] == "pending" and o["kind"] in ("song", "drop", "calm", "build") and o["t"] - MORE_S <= hn <= o["t"] + 1.0
                   for o in self.orders)
        if (stored.get("more") if stored is not None else (near and not stems_only)):   # a wider draw: more songs, other parts
            more = [c for c in CN.candidates(m, MORE_SONGS, random.Random(f"{self.seed}|{now:.2f}|more"), pool=list(d._keys()))
                    if not c[0].endswith("stays)") and c[6] not in ("keep", "stem remix", "layer", "insert", CN.CUT_LABEL)]
            have = {c[0] for c in cands}
            more = [c for c in more if c[0] not in have]
            cands = list(cands) + more
            sc = np.concatenate([sc, np.full(len(more), float(sc.min()) - 1.0)])       # (not scored by the net)
            cur["more"] = True
        tiers = bool(getattr(d._net[0], "tiers", False))
        stays = np.array([c[0].endswith("stays)") for c in cands])
        scf = np.where(stays, -1e9, sc)
        dead = bool(stems_only and not tiers and not m.get("blend"))     # the director takes no pick at all here
        if stems_only:
            ok = ("layer", CN.CUT_LABEL) if tiers else (CN.CUT_LABEL,)
            scf = np.where([i == 0 or c[6] in ok for i, c in enumerate(cands)], scf, -1e9)
        scf[0] = sc[0]
        k_net = int(np.argmax(scf[:n_own]))
        st_key = m["key"]
        sa = GR.struct().get(st_key)
        info = {}
        inf = lambda i: info.setdefault(i, _classify(cands[i], m, sa, GR, CN, meta))
        heard = lambda x: now + (float(x) - CN.DEC) + LAG_S
        db = meta[st_key]["db"] if st_key in meta else []
        bar = float(np.median(np.diff(db))) if len(db) > 8 else 2.0
        k, why, order, pick = k_net, "net", None, None
        offered = []
        if stored is not None:
            for o in self.orders:                          # what the marks had seen by now, as when it was first played
                if o["id"] in (stored.get("off") or []):
                    o["offered"] += 1
                    o["seen"] += 1
        if stored is not None:                             # replay the stored decision by name
            k = next((i for i, c in enumerate(cands) if c[0] == stored["name"]), None)
            if k is None or scf[k] <= -1e8 and k != 0:
                self._break(now, "a stored move was not on offer again: " + stored["name"][:60])
                stored, k = None, k_net
            else:
                why = stored.get("why", "net")
                order = next((o for o in self.orders if o["id"] == stored.get("mark")), None)
                self.lock["replayed"] += 1
                self.lock["kept_until"] = round(now, 2)
        if stored is None:
            sp = self.in_nothing(hn)
            silent = sp is not None and sp["kind"] == "nothing"
            if True:
                for o in self.orders:
                    if o["state"] != "pending" or o["kind"] in SPANS or hn < o["t"] - OPEN[o["kind"]] or silent or FB_ONLY:
                        continue
                    if hn > o["t"] + 20.0:
                        continue
                    partner = next((x for x in self.orders if x["id"] == o.get("with")), None)
                    if o["kind"] == "drop" and partner is not None and partner["state"] == "pending":
                        continue                           # one move with the song change marked at the same instant
                    o["seen"] += 1
                    if dead or (stems_only and o["kind"] != "hit"):
                        o["blocked"] += 1
                    n0 = o["offered"]
                    pick = None if dead else self._eligible(o, cands, scf, inf, heard, bar, n_own)
                    if o["offered"] > n0:
                        offered.append(o["id"])
                    if pick is not None:
                        k, why, order = pick["k"], "mark", o
                        break
                else:
                    pick = None
                if why != "mark" and sp is not None:       # inside a stretch: nothing else moves
                    k, why, order = 0, "mark", sp
                if why != "mark":                          # the net's own pick: anything, unless it gets in a mark's way
                    allow = np.ones(len(cands), bool)
                    allow[n_own:] = False                  # the wider draw is only for the marks
                    vt = {}
                    if cur.get("extra"):
                        allow[1:] = False                  # asked only because a mark is near (not one of its own decisions)
                    else:
                        for i in range(1, n_own):          # nothing off the beat
                            gr = inf(i).get("grid") if scf[i] > -1e8 else None
                            if gr is not None and gr[1] is not None and abs(gr[1]) > GRID[gr[0]]:
                                allow[i] = False
                                vt[i] = (None, f"it would have landed {abs(gr[1]):.2f} s off the song's {gr[0]} line")
                        for o in self.orders:
                            if o["t"] - 90 > hn or (o["state"] != "pending" and o["kind"] not in SPANS):
                                continue
                            if o["kind"] in SPANS:
                                if o["t_end"] <= hn:
                                    continue
                                lo, hi = o.get("from", o["t"]) - 1.0, o["t_end"]
                                rs = "it would still be playing when the way out to your no-music stretch has to start" if o["kind"] == "nothing" \
                                    else "it would be heard inside the stretch you want left as it is"
                            elif o["kind"] == "hit":
                                lo, hi = o["t"] - 0.5, o["t"] + 0.5
                                rs = "the music would be out on your hit mark"
                            else:
                                lo, hi = o["t"] - NEED[o["kind"]], o["t"] + 0.5
                                rs = f"it would still be playing when the move for your {KNAME[o['kind']]} mark has to start"
                            for i in range(1, n_own):
                                if allow[i] and scf[i] > -1e8 and (o["kind"] != "hit" or cands[i][0].startswith("dj: music out")):
                                    a, b = inf(i)["span"]
                                    if heard(b) + 0.3 > lo and heard(a) < hi:
                                        allow[i] = False
                                        vt[i] = (o["id"], rs)
                                    elif o["kind"] == "song" and cands[i][6] in CN.SONG_CHANGE and o["t"] - 45.0 <= hn:
                                        allow[i] = False
                                        vt[i] = (o["id"], f"you marked a song change {o['t'] - hn:.0f} s ahead")
                    k2 = int(np.argmax(np.where(allow, scf, -1e9)))
                    if scf[k2] <= -1e8:
                        k2 = 0
                    if k2 != k_net:
                        why = "wait" if cur.get("extra") else "held"
                        if k_net in vt:
                            kv, tv = _text(cands[k_net][0], cands[k_net][6], inf(k_net)["to"])
                            a, b = inf(k_net)["span"]
                            cur["veto"] = {"t": round(hn, 2), "name": cands[k_net][0], "kind": kv, "text": tv, "why": vt[k_net][1], "mark": vt[k_net][0],
                                           "score": round(float(sc[k_net]), 3), "took": None, "start": round(heard(a), 2), "end": round(heard(b), 2),
                                           "parts": inf(k_net).get("parts")}
                    k = k2
                    if cur.get("extra") and k == 0 and why == "net":
                        why = "wait"
        mask = np.zeros(len(cands), bool)
        mask[k] = True
        self.mask, self.hit = mask, None
        got = {}

        def tr2(rule=None, song=None, **kw):
            got.update(kw)
            return _tr(rule=rule, song=song, **kw)
        cue = orig(m, cands, sc, now, position, stems_only, tr2, _nm, _kd, meta)
        self.mask = None
        out = got.get("out") or ("MOVE" if cue is not None else "hold")
        c = cands[k]
        ci = inf(k)
        kind, text = _text(c[0], c[6], ci["to"]) if k else ("keep", "keep")
        rec = {"t": round(now, 2), "k": int(k), "name": c[0], "kind": kind, "why": why, "out": out,
               "score": round(float(sc[k]), 4), "stay": round(float(sc[0]), 4), "sg": cur.get("sg"),
               "extra": bool(cur.get("extra")), "busy": bool(stems_only)}
        if cur.get("forced"):
            rec["forced"] = True
        veto = stored.get("veto") if stored is not None else cur.get("veto")
        if veto:
            veto = dict(veto, took=text)
            rec["veto"] = veto
            self.vetoes.append(veto)
        if cur.get("more"):
            rec["more"] = True
        if offered:
            rec["off"] = offered
        if order is not None:
            rec["mark"] = order["id"]
        if k_net != k:
            rec["net"] = cands[k_net][0]
        mv = None
        if out == "MOVE" and k:
            land = heard(c[4])
            start = heard(ci["tj"])
            if self.hit is not None:                       # a layer: where the player really put it
                what, secs = self.hit
                mm = re.search(r"lands in ([0-9.]+) s", what)
                land = now + (float(mm.group(1)) if mm else float(secs)) + LAG_S
                start = now + float(secs) + LAG_S if mm else land
            anchor = next((heard(x) for kd, x, _ in ci["uses"] if order is not None and kd == order["kind"]), None)
            if anchor is not None and self.hit is None:
                land = anchor
            mv = {"t": round(land, 2), "start": round(start, 2), "decided": round(now, 2), "kind": kind, "text": text,
                  "by": "mark" if why == "mark" else "net", "score": round(float(sc[k]), 3), "stay": round(float(sc[0]), 3),
                  "end": round(heard(ci["span"][1]), 2)}
            gp = (ci.get("gpk") or {}).get(order["kind"]) if order is not None else None
            gp = gp or ci.get("gp")
            if gp is not None and self.hit is None and gp[0] is not None:
                mv["gp"] = [gp[0], round(float(gp[1]), 3), gp[2]]
            top = [i for i in np.argsort(-scf[:n_own]) if i != k and scf[i] > -1e8][:3]       # what else it had, by its own scores
            mv["alts"] = [{"text": "keep playing as it is" if i == 0 else _text(cands[i][0], cands[i][6], inf(i)["to"])[1],
                           "score": round(float(sc[i]), 3)} for i in top]
            if ci.get("parts"):
                mv["parts"] = ci["parts"]
            if kind in ("song", "jump"):
                cur_tr = getattr(self.d.player, "now_playing", lambda: None)()
                mv["from"] = getattr(cur_tr, "title", None)
                mv["to"] = ci["to"].get("title") if kind == "song" else None
                mv["role"] = ROLE.get(ci["to"].get("role") or "", ci["to"].get("role") or "")
                mv["join"] = "remix" if "stem" in c[6] else c[6]
            if c[0].startswith("layer big hit"):
                mv["big"] = True
            if k >= n_own:
                mv["wide"] = True
            if order is not None:
                mv["mark"] = order["id"]
            self.moves.append(mv)
            rec["land"] = mv["t"]
        self.decisions.append(rec)
        if order is not None and order["kind"] not in SPANS and why == "mark":
            if out == "MOVE":
                order["state"] = "done"
                res = {"status": "done", "kind": order["kind"], "t": order["t"], "decided": round(now, 2), "name": c[0],
                       "text": text, "move_kind": kind, "land": mv["t"], "err": round(mv["t"] - order["t"], 2),
                       "score": rec["score"], "stay": rec["stay"], "attempt": f"{now:.2f}|{c[0]}", "_move": mv}
                old = (self.prev.get("results") or {}).get(order["id"]) if stored is not None else None
                if old and old.get("status") == "done" and old.get("name") == c[0]:
                    res.update({x: old[x] for x in ("rank", "of", "note", "tried", "net_pick", "tier", "wide") if x in old})
                else:
                    res.update(rank=pick["rank"] if pick else 0, of=pick["of"] if pick else 1, note=pick["note"] if pick else "",
                               tier=pick["tier"] if pick else 0, wide=bool(k >= n_own),
                               net_pick=_text(cands[k_net][0], cands[k_net][6], inf(k_net)["to"])[1] if k_net else "keep")
                    try:
                        e = CN.e_rows(m, cands, d._net[0].ne_)[k]
                    except Exception:
                        e = []
                    row = d.rows[-1] if d.rows else {}
                    res["tried"] = {"name": c[0], "kind": kind, "text": text, "score": rec["score"], "stay": rec["stay"],
                                    "lead_s": round(float(c[4]) - CN.DEC, 2), "blend_s": ci["to"].get("blend_s", 0),
                                    "to": ci["to"], "route": {"kind": c[2].get("kind"), "layers": [
                                        {"name": str(l.get("name")), "t0": round(float(l.get("t0", 0)) - CN.DEC, 2),
                                         "t1": round(min(float(l.get("t1", 0)), 999.0) - CN.DEC, 2)} for l in (c[2].get("layers") or [])]},
                                    "song_match": [round(float(x), 4) for x in e],
                                    "song": {"key": st_key, "title": (meta.get(st_key) or {}).get("title", "")[:60],
                                             "at": round(float(m["pdec"]), 2), "role": GR.role_at(sa, m["pdec"]) if sa else "",
                                             "played_s": round(float(m.get("song_s", 0)), 1)},
                                    "game": {"near": row.get("foe20"), "kills": row.get("kills"), "tension": row.get("tens"),
                                             "boss": bool(m.get("boss")), "moments": [list(x) for x in (m.get("mo") or [])[-4:]]}}
                self.results[order["id"]] = res
                dr = next((x for x in self.orders if x["id"] == order.get("with") and x["state"] == "pending"), None)
                if order["kind"] == "song" and dr is not None and ci.get("bigland"):       # the drop marked with it: one move
                    dr["state"] = "done"
                    self.results[dr["id"]] = dict(res, kind="drop", t=dr["t"], err=round(mv["t"] - dr["t"], 2), tier=0,
                                                  text="one move with your song change: the new song comes in on its big part",
                                                  attempt=res["attempt"] + "|with song", _move=mv)
            else:
                order["refused"] += 1                      # the player could not place it; the next decision tries again
        return cue

    def _eligible(self, o, cands, scf, inf, heard, bar, n_own=10**9):
        """The move to take for this mark at this decision, or None = wait for a later one."""
        T, kind = o["t"], o["kind"]
        tol = min(0.35, max(0.2, bar / 8)) if kind == "hit" else min(2.0, max(0.8, bar / 2))
        E = []
        for i in range(1, len(cands)):
            if scf[i] <= -1e8:
                continue
            gr = inf(i).get("grid")
            if gr is not None and gr[1] is not None and abs(gr[1]) > GRID[gr[0]] and any(kd == kind for kd, _, _ in inf(i)["uses"]):
                o["offgrid"] = o.get("offgrid", 0) + 1     # it would land off the beat / bar line
                continue
            for kd, x, tier in inf(i)["uses"]:
                if kd == kind:
                    if kind == "song" and o.get("with"):       # with a drop on the same instant: onto a big part first
                        tier = 0 if inf(i).get("bigland") else 1
                    E.append({"k": i, "e": heard(x) - T, "tier": tier, "long": inf(i)["long"], "s": float(scf[i]),
                              "fixed": bool(inf(i).get("fixed")),
                              "same": (cands[i][5], cands[i][0].split("[", 1)[1] if "[" in cands[i][0] else cands[i][0])})
        if not E:
            return None
        o["offered"] += 1
        best = min(E, key=lambda x: abs(x["e"]))
        if o["closest"] is None or abs(best["e"]) < abs(o["closest"]):
            o["closest"] = round(best["e"], 2)
        if o.get("any"):                                   # the last moment for a song change: the closest on offer
            x = min(E, key=lambda x: (abs(x["e"]), -x["s"]))
            return dict(x, rank=0, of=1, note="the closest song change on offer")
        ok = [x for x in E if x["e"] >= -tol]
        if not ok:
            return None                                    # everything on offer would land too early: wait
        if min(x["e"] for x in ok) > ACC[kind]:
            return None                                    # too late to be the mark: the fallback takes it, on time
        near = [x for x in ok if x["e"] <= tol]
        if not near and any(x["e"] < -tol and not x["fixed"] for x in E):
            return None                                    # a move that is too early now comes closer at a later decision
        pool = near or [x for x in ok if x["e"] <= min(y["e"] for y in ok) + 0.15]
        note = "" if near else "nothing could land closer"
        t0 = min(x["tier"] for x in pool)
        pool = [x for x in pool if x["tier"] == t0]
        if t0 == 2:
            note = (note + "; " if note else "") + "this song has no big part, so it changed to a song that has one"
        if kind in ("calm", "song") and t0 == 0:
            lng = [x for x in pool if x["long"]]
            if lng:
                pool = lng
            else:
                note = (note + "; " if note else "") + "no long blend was on offer"
        pool.sort(key=lambda x: -x["s"])
        uniq = lambda xs: [x for j, x in enumerate(xs) if not any(y["same"] == x["same"] and abs(y["e"] - x["e"]) < 0.05 for y in xs[:j])]
        pool = uniq(pool)                                  # several slots can hold the very same blend: one of each
        rr = self.rerolls.get(o["id"]) or {}
        n = int(rr.get("n", 0))
        if n and len(pool) < 2:                            # a re-roll with one move in the pool: any that fits the window
            pool = uniq(sorted([x for x in ok if x["e"] <= ACC[kind]], key=lambda x: (x["tier"], -x["s"])))
        if n and rr.get("mode") == "random":
            r = random.Random(f"{self.seed}|{o['id']}|{n}").randrange(len(pool))
        else:
            r = n % len(pool)
        if n and len(pool) < 2:
            note = (note + "; " if note else "") + "no other move of this kind was on offer"
        if pool[r]["k"] >= n_own:
            note = (note + "; " if note else "") + "from a wider draw of moves (not scored by the net)"
        return dict(pool[r], rank=r, of=len(pool), note=note)

    def _why(self, o) -> str:
        """Why no move of the right kind carried this mark out."""
        kind = o["kind"]
        if FB_ONLY:
            return "test: fallbacks only"
        if o["seen"] == 0:
            return "Conductor was not deciding here (another move was being lined up, or it had not taken over yet)"
        if o["offered"] == 0 and o["blocked"] >= 0.6 * o["seen"]:
            return "another move was still playing before it, so nothing new could start"
        if o["offered"] == 0:
            return _WHY_NONE[kind]
        if o.get("offgrid") and o["closest"] is None:
            return "the moves of this kind on offer would have landed off the song's beat / bar line"
        if o["refused"]:
            return "the player could not place it (the song's pieces were not ready, or another move was in the way)"
        return f"the nearest such move would have landed {o['closest']:+.1f} s from your mark" if o["closest"] is not None else _WHY_NONE[kind]

    def _fail(self, o, end=False):
        if o["state"] not in ("pending", "absorbed"):
            return
        o["state"] = "failed"
        self.results[o["id"]] = {"status": "failed", "kind": o["kind"], "t": o["t"], "closest": o["closest"],
                                 "reason": "this mark is outside the stretch that was played"}

    def _in_charge_at(self, t):
        return any(abs(x["t"] - t) < 30 for x in self.decisions)

    def finish(self, level=()):
        """level: [(heard time, loudness of that 0.1 s of the rendered audio)]."""
        for o in self.orders:
            if o["kind"] == "nothing":
                span, upto = o["t_end"] - o["t"], o.get("end", o["t_end"])
                lv = [v for t, v in level if o["t"] <= t < upto]
                quiet = [t for t, v in level if o["t"] - 10 <= t < o["t_end"] + 10 and v < SILENT]
                sil = round(STEP * sum(1 for v in lv if v < SILENT), 1)
                base = {"kind": "nothing", "t": o["t"], "t_end": o["t_end"], "span_s": round(span, 1), "silent_s": sil,
                        "fade_start": o.get("fade"), "back_start": o.get("back"),
                        "silent_from": round(min(quiet), 2) if quiet else None, "silent_to": round(max(quiet) + STEP, 2) if quiet else None}
                if "exit" not in o or not lv:
                    self.results[o["id"]] = dict(base, status="failed", reason="the stretch is outside what was played")
                else:
                    ex, en = o["exit"], o.get("entry") or {"tier": "-", "name": "not reached", "text": "the audition ended before the music came back"}
                    cut_ = f" (at your {KNAME.get(o.get('cut_by'), o.get('cut_by'))} mark, {o['t_end'] - upto:.1f} s before the stretch's end)" if upto < o["t_end"] - 0.05 else ""
                    short = "" if sil >= 0.9 * (upto - o["t"]) - 0.6 else " (not all of it was silent)"
                    sf_ = base["silent_from"] if base["silent_from"] is not None else o["t"]
                    self.results[o["id"]] = dict(base, status="done", err=round(sf_ - o["t"], 2), warn=bool(short) or ex["tier"] == "c" or en["tier"] == "c",
                                                 exit_tier=ex["tier"], exit=ex["name"], entry_tier=en["tier"], entry=en["name"], land=ex["stop"],
                                                 text=f"no music for {sil:.1f} s of the {span:.1f} s{short}. Out: {ex['text']}. Back in{cut_}: {en['text']}",
                                                 attempt=f"nothing|{o['t']:.2f}|{o['t_end']:.2f}|{ex['tier']}|{en['tier']}|{ex['stop']}",
                                                 tried={"name": "no music: " + ex["name"] + " / " + en["name"], "kind": "part", "exit": ex, "entry": en,
                                                        "silent_s": sil, "span_s": round(span, 1), "like": "dj: music out"})
            elif o["kind"] == "keep":
                inside = [mv for mv in self.moves if o["t"] <= mv["t"] <= o["t_end"] or o["t"] <= mv["start"] <= o["t_end"]]
                held = sum(1 for x in self.decisions if x.get("mark") == o["id"])
                if inside and (held or any(o["t"] - 5 <= t <= o["t_end"] + 5 for t, _ in level)):
                    mv = min(inside, key=lambda x: x["start"])     # a mark's own move comes first, also inside a stretch
                    whose = "the move for one of your marks" if mv.get("by") == "mark" else "a move of Conductor's own"
                    self.results[o["id"]] = {"status": "done", "kind": "keep", "t": o["t"], "t_end": o["t_end"], "warn": True,
                                             "err": round(max(o["t"], mv["start"]) - o["t_end"], 2),
                                             "text": f"left as it was for {max(0.0, mv['start'] - o['t']):.1f} s of the {o['t_end'] - o['t']:.1f} s; then {whose} began ({mv['text']})",
                                             "attempt": f"keep|{o['t']:.2f}|{o['t_end']:.2f}|{mv['start']}",
                                             "tried": {"name": "keep", "kind": "keep", "text": "keep", "held": held, "cut_by": mv["text"]}}
                elif not held:
                    self.results[o["id"]] = {"status": "failed", "kind": "keep", "t": o["t"], "t_end": o["t_end"],
                                             "reason": "the stretch is outside what was played, or Conductor was not deciding there"}
                else:
                    self.results[o["id"]] = {"status": "done", "kind": "keep", "t": o["t"], "t_end": o["t_end"], "err": 0.0,
                                             "text": f"left as it was ({held} decisions held)", "attempt": f"keep|{o['t']:.2f}|{o['t_end']:.2f}",
                                             "tried": {"name": "keep", "kind": "keep", "text": "keep", "held": held}}
            elif o["state"] == "absorbed":
                way, S = o["absorbed"]
                if "exit" not in S:
                    self._fail(o, end=True)
                else:
                    en = S.get("entry") or {"text": "the audition ended before the music came back", "land": S["end"]}
                    text = ("the calm-down into the silence. " + S["exit"]["text"]) if way == "into" else ("out of the silence: " + en["text"])
                    land = (S["exit"].get("jump") or S["exit"]["stop"]) if way == "into" else en.get("land", S["end"])
                    self.results[o["id"]] = {"status": "done", "kind": o["kind"], "t": o["t"], "text": text, "tier": "with the no-music stretch",
                                             "land": round(land, 2), "err": round(land - o["t"], 2), "rank": 0, "of": 1, "note": "",
                                             "attempt": f"{o['kind']}|{way} silence|{o['t']:.2f}", "_S": S["id"], "_way": way,
                                             "tried": {"name": f"{way} silence", "kind": "part", "text": text}}
            elif o["state"] == "pending":
                self._fail(o, end=True)
        byid = {}
        for mv in self.moves:
            gp = mv.get("gp")
            if gp is None:
                continue
            st = GR_struct().get(gp[0]) or {}
            arr = np.asarray(st.get("beats" if gp[2] == "beat" else "db", []), float)
            i0 = next((i for i, x in enumerate(self.track) if x[0] >= mv["decided"] - 1e-6), len(self.track))
            hit_ = next((x for x in self.track[i0:i0 + 600] if x[1] == gp[0] and -1e-3 <= x[2] - gp[1] < 0.2), None)
            if hit_ is not None:                           # the step in which the audio reached that place in the song
                tt = round(hit_[0] - (hit_[2] - gp[1]) + LAG_S, 2)
                if mv.get("what") == "out" and "land" in mv:
                    mv["land"] = tt
                else:
                    mv["t"] = tt
            if len(arr) >= 4:
                e = float(gp[1] - arr[int(np.argmin(np.abs(arr - gp[1])))])
                mv["grid"] = {"unit": gp[2], "err": round(e, 3), "on": bool(abs(e) <= GRID[gp[2]]) and hit_ is not None, "reached": hit_ is not None}
                if mv.get("mark"):
                    byid[(mv["mark"], mv.get("what"))] = mv
        for o in self.orders:
            r, mv = self.results.get(o["id"]), byid.get((o["id"], None))
            if r is not None and mv is not None and r.get("fallback"):
                r["land"], r["err"] = mv["t"], round(mv["t"] - r["t"], 2)
        for r in self.results.values():
            mv = r.pop("_move", None)
            if mv is not None:                             # the player may have moved a switch to a later bar
                r["land"], r["err"] = mv["t"], round(mv["t"] - r["t"], 2)
        for rid, r in self.results.items():                # every landing against the grid of the song that was playing
            if r.get("status") == "done" and r.get("land") is not None and r.get("kind") != "keep":
                unit = "beat" if r["kind"] == "hit" else "bar"
                if r["kind"] == "nothing":                 # the way out (the bar it leaves on) and the way back in
                    ex, en = r["tried"]["exit"], r["tried"]["entry"]
                    tg = ex.get("jump") if ex["tier"] == "a" else ex["stop"] if ex["tier"] in ("b", "c") else None
                    mo, mi = byid.get((rid, "out")), byid.get((rid, "in"))
                    if mo is not None or tg is not None:
                        r["grid"] = mo["grid"] if mo is not None else self.grid_of(tg, "bar")
                    if mi is not None or en.get("land") is not None:
                        r["grid_in"] = mi["grid"] if mi is not None else self.grid_of(en["land"], "bar")
                        if mi is not None:
                            en["land"] = mi["t"]
                    continue
                if "_S" in r:                              # carried out by the stretch's way out / way back in
                    m2 = byid.get((r.pop("_S"), "in" if r.pop("_way") == "out" else "out"))
                    if m2 is not None:
                        r["land"] = m2.get("land", m2["t"]) if m2.get("what") == "out" else m2["t"]
                        r["err"], r["grid"] = round(r["land"] - r["t"], 2), m2["grid"]
                        continue
                mv = byid.get((rid, None))
                r["grid"] = mv["grid"] if mv is not None and abs(mv["t"] - r["land"]) < 0.02 else \
                    self.grid_of(r["land"], unit, half=str(r.get("name", "")).startswith(("layer", "insert")))
        for mv in self.moves:
            if mv.get("kind") in ("hit", "song", "jump", "part") and "t" in mv and "grid" not in mv:
                mv["grid"] = self.grid_of(mv.get("land", mv["t"]), "beat" if mv["kind"] == "hit" else "bar", half=mv["kind"] == "hit" and not mv.get("fallback"))

    def grid_of(self, t_heard, unit, half=False):
        """{"unit", "err" (s from the nearest beat / bar line of the song playing just after), "on"}; err None = no grid."""
        from .nn import gpu_routes as GR
        import bisect
        td = float(t_heard) - LAG_S
        ts = [x[0] for x in self.track]
        i = bisect.bisect_left(ts, td + 0.3)
        if i >= len(ts) or self.track[i][1] is None:
            return {"unit": unit, "err": None, "on": None}
        now_i, key, pos = self.track[i]
        st = GR.struct().get(key) or {}
        arr = np.asarray(st.get("beats" if unit == "beat" else "db", []), float)
        if len(arr) < 4:
            return {"unit": unit, "err": None, "on": None}
        p_ = pos - (now_i - td)
        e = float(p_ - arr[int(np.argmin(np.abs(arr - p_)))])
        name = unit
        if half and abs(e) > GRID[unit] + 0.011:           # a hit layer may sit on the half-beat
            arr = (arr[1:] + arr[:-1]) / 2
            e, name = float(p_ - arr[int(np.argmin(np.abs(arr - p_)))]), "half-beat"
        return {"unit": name, "err": round(e, 3), "on": bool(abs(e) <= GRID[unit] + 0.011)}


def _hook(d, plan: _Plan):
    """The director's own methods, wrapped on this one instance (the class and the game's director are untouched)."""
    from . import net_director as ND
    plan.d = d
    cls = ND.NetDirector
    mom, stems, free = cls._moment.__get__(d), cls._stems.__get__(d), cls._free.__get__(d)

    def _moment(now, position):
        plan.moment(now)
        return mom(now, position)

    def _stems(top, rhythm, now=None, drums=None, bass=None, at=None):
        return plan.stems(stems, top, rhythm, now, drums=drums, bass=bass, at=at)

    def _free(m, cands, sc, now, position, stems_only, _tr, _nm, _kd, meta):
        return plan.free(free, m, cands, sc, now, position, stems_only, _tr, _nm, _kd, meta)

    def _ask(m, cands):
        return plan.mask, True
    for n, f in (("_moment", _moment), ("_stems", _stems), ("_free", _free), ("_ask", _ask)):
        object.__setattr__(d, n, f)                        # (the director hands unknown names to the one underneath)
    d._starts, d._recent = [], []


def _lock_from(prev, orders, rerolls, reseed, sim_start, model_stamp, lib_stamp, seed, fresh):
    """(game time up to which the stored decisions are replayed, why not) from what changed since the stored trace."""
    if fresh or not prev:
        return None, "no stored trace" if not prev else "asked to start over"
    if prev.get("v") != V or prev.get("model") != model_stamp or prev.get("library") != lib_stamp or prev.get("seed") != seed:
        return None, "the net, the song library or the seed changed"
    if abs(float(prev.get("sim_start", -1)) - sim_start) > 0.01:
        return None, "the stretch starts at another time"
    lock = float(prev.get("sim_end", 0.0)) + 1.0
    old = {o["id"]: o for o in prev.get("marks_used") or []}
    new = {o["id"]: o for o in orders}
    key = lambda o: (o["kind"], o["t"], o.get("t_end"))
    for i in set(old) | set(new):
        a, b = old.get(i), new.get(i)
        if a is None or b is None or key(a) != key(b):
            lock = min(lock, min(o["t"] for o in (a, b) if o is not None) - MARGIN_S)
    pr = prev.get("rerolls") or {}
    for i in set(pr) | set(rerolls):
        if pr.get(i) != rerolls.get(i):
            res = (prev.get("results") or {}).get(i) or {}
            o = new.get(i) or old.get(i)
            t = res.get("decided") if res.get("status") == "done" else (o["t"] - OPEN.get(o["kind"], 22.0) - LAG_S - 1.0) if o else None
            if t is not None:
                lock = min(lock, float(t) - 0.01)
    was = {(round(float(t), 2), int(s)) for t, s in prev.get("reseed") or []}
    for t, s in reseed:
        if (round(float(t), 2), int(s)) not in was:
            lock = min(lock, float(t))
    return lock, None


class _StreamWav:
    """2026-12-18 user: the audition plays while it is being made. 16-bit stereo WAV written straight to its final name,
    its header already saying how long it will be, each step flushed, so the page can play what is there (the server
    hands out a range as soon as its bytes are on disk). If it ends early, the header is put right at the close."""

    def __init__(self, path, sr, frames_total):
        import struct
        self.f, self.n, self.sr, self.st = open(path, "wb"), 0, sr, struct
        self.f.write(self._head(frames_total))
        self.f.flush()
        self.total = frames_total

    def _head(self, frames):
        d = frames * 4
        return self.st.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + d, b"WAVE", b"fmt ", 16, 1, 2, self.sr, self.sr * 4, 4, 16, b"data", d)

    def write(self, pcm):
        self.f.write(pcm.tobytes())
        self.f.flush()
        self.n += len(pcm)

    def close(self):
        if self.n != self.total:
            self.f.seek(0)
            self.f.write(self._head(self.n))
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _stamp(path):
    try:
        s = os.stat(path)
        return f"{os.path.basename(path)}|{s.st_size}|{int(s.st_mtime)}"
    except OSError:
        return None


# ── the render ──────────────────────────────────────────────────────────────────────────────────────────────
def render(rec: str, mission: int, t_from: float | None = None, t_to: float | None = None, whole: bool = False,
           seed: int | None = None, reroll_mark: str | None = None, rand: bool = False, reroll_from: float | None = None,
           fresh: bool = False, marks_file: str | None = None, tag: str = "", status=None, playlist: str = "") -> dict:
    """Play the stretch with the marks as orders. Call inside nn.gpu.job(), after the net's switches are set (main())."""
    import contextlib
    say = status or (lambda **kw: None)
    say(state="rendering", phase="reading the recording", pct=0)
    with contextlib.redirect_stdout(sys.stderr):           # (the library and the director print as they load)
        return _render(rec, mission, t_from, t_to, whole, seed, reroll_mark, rand, reroll_from, fresh, marks_file, tag, say, playlist)


def playlists() -> list:
    """Names of the playlists an audition can play: the registered ones whose folder is there."""
    from .playlists import all_playlists
    return [n for n, f in all_playlists().items() if os.path.isdir(f)]


_LIBS: dict = {}                 # 2026-12-18: the spot worker keeps the libraries it loaded (one process, many renders)


def _library(playlist: str = ""):
    """(library, playlist name). No name: the one auditions always used (the first of tune.PLAYLISTS)."""
    if playlist in _LIBS:
        return _LIBS[playlist]
    _LIBS[playlist] = _library_load(playlist)
    return _LIBS[playlist]


def _library_load(playlist: str = ""):
    if not playlist:
        from .train_libs import _libs
        libs = _libs()
        name = next(iter(libs))
        return libs[name][0], name
    from .library import Library
    from .playlists import all_playlists
    pls = all_playlists()
    if playlist not in pls or not os.path.isdir(pls[playlist]):
        raise ValueError("no playlist called " + playlist)
    lib = Library.build(pls[playlist], os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
    if not lib.tracks:
        raise ValueError("that playlist has no analysed songs yet")
    return lib, playlist


def _render(rec, mission, t_from, t_to, whole, seed, reroll_mark, rand, reroll_from, fresh, marks_file, tag, say, playlist="") -> dict:
    import collections
    import contextlib
    import io
    import soundfile as sf
    t_wall = time.time()
    md = read_marks(rec, mission, marks_file)
    orders = _orders(md["marks"])
    ignored = [str(m.get("id")) for m in md["marks"] if m.get("kind") == "wrong"]
    # 2026-12-18 user: with none of the user's marks, the marker's guesses are the orders; with no guesses either,
    # Conductor plays the whole mission by itself. (Between marks it always decides by itself: marks say what must
    # happen where, not that nothing else happens.)
    from . import mark_data as MD
    # 2026-12-18 user: the guesses play too, not only when there are no marks of the user's: every guess still left
    # (not deleted, not kept) joins the user's marks, unless it sits within GUESS_GAP_S of one of them or inside
    # one of their stretches - there the user's own mark says what happens.
    own = orders
    guess = []
    for o in _orders(MD._rough_left(rec, mission, md)):
        a, b = o["t"], o.get("t_end", o["t"])
        if any(a - GUESS_GAP_S <= m.get("t_end", m["t"]) and m["t"] - GUESS_GAP_S <= b for m in own):
            continue
        guess.append(dict(o, guess=True))
    orders = sorted(own + guess, key=lambda o: (o["t"], o["id"]))
    md = dict(md, guesses=bool(guess), n_guesses=len(guess))
    if not orders and t_from is None and t_to is None:
        whole = True
    if not md.get("span"):
        md = dict(md, span=list(MD.rec_info(rec)["missions"][mission]))
    from . import moments as M                             # (few threads, low priority: set when it loads)
    from . import net_director as ND
    from .players import LocalPlayer
    from .profile import GameState, Profile
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass
    os.environ.pop("CONDUCTOR_TIER_TEST", None)
    path = os.path.join(HERE, "recordings", rec + ".jsonl")
    ev = M._events(path)
    want = md.get("span")
    spans = M._missions(ev)
    if not spans:
        raise ValueError("no mission in this recording")
    span = max(spans, key=lambda s: min(s[1], want[1]) - max(s[0], want[0]))
    last_t = max([o.get("t_end", o["t"]) + (FADE_IN_S if o["kind"] == "nothing" else 0.0) for o in orders] or [span[1]])
    a_from = span[0] if whole else max(span[0], (orders[0]["t"] - PAD_S) if t_from is None else float(t_from))
    a_to = span[1] if whole else min(span[1], (last_t + PAD_S) if t_to is None else float(t_to))
    sim_start = round(max(span[0] - 1.0, a_from - PREROLL_S), 1)
    if a_to <= a_from:
        raise ValueError("nothing to play: the stretch is empty")
    lib, playlist = _library(playlist)
    model = os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt")
    model_stamp = _stamp(model)
    lib_stamp = hashlib.sha1("\n".join(sorted(t.title for t in lib.tracks)).encode("utf-8")).hexdigest()[:12]
    prev = _jload(trace_path(rec, mission, tag)) or {}
    seed = int(prev.get("seed", 1) if seed is None else seed)
    rerolls = {k: dict(v) for k, v in (prev.get("rerolls") or {}).items()} if not fresh else {}
    reseed = [[float(t), int(s)] for t, s in (prev.get("reseed") or [])] if not fresh else []
    if reroll_mark:
        r = rerolls.get(reroll_mark) or {"n": 0}
        rerolls[reroll_mark] = {"n": int(r.get("n", 0)) + 1, "mode": "random" if rand else "next"}
    if reroll_from is not None:
        reseed.append([round(float(reroll_from), 2), max([seed] + [s for _, s in reseed]) + 1])
    lock_until, no_lock = _lock_from(prev, orders, rerolls, reseed, sim_start, model_stamp, lib_stamp, seed, fresh)
    plan = _Plan(orders, seed, reseed, rerolls, prev if lock_until is not None else None, lock_until, a_from)
    if no_lock and prev:
        plan.lock["why"] = no_lock
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
    except Exception:
        pass
    # the director and the player, wired as net_director.snippet wires them (the game's own memory files untouched)
    os.makedirs(CACHE, exist_ok=True)
    ND._NET_RECENT = os.path.join(CACHE, f"_net_recent_{os.getpid()}.json")
    for f_ in (ND._NET_RECENT,):
        try:
            os.remove(f_)
        except OSError:
            pass
    say(phase="loading the songs and the net")
    d = ND.NetDirector(lib)
    d._pick_rng = random.Random(f"{seed}|first song")      # the calm start's dice (unseeded in the game): fixed here
    gs = GameState(Profile.load(os.path.join(HERE, "profiles", "darktide.json")))
    pl = LocalPlayer(stream=False, log=False)
    pl.play = lambda cue: (pl.set_layer(cue.layer if cue.layer is not None else 1.0, 0.25) if cue.action == "layer"
                           else pl.set_loop(cue.loop) if cue.action == "loop" else pl._start(cue))
    d.gs, d.player = gs, pl
    rf, sight = None, None
    if hasattr(pl, "accent"):
        from .reflex import Reflex
        rf = Reflex(pl)
        rf.m.hist = collections.deque(maxlen=100000)
        try:
            from .nn.foresee import Sight
            sight = Sight.of(model)
        except Exception:
            sight = None
        d.sight = sight
        rf.m.sight = sight if sight is not None and sight.at else None
        d.soft = rf
        _pn = rf.play_net

        def _play_net(name, t_):
            r = _pn(name, t_)
            if r is not None:
                plan.hit = (str(r[0]), float(r[1]))
            return r
        rf.play_net = _play_net
    _hook(d, plan)
    base_threads = set(threading.enumerate())

    def settle():                                          # background loads (a song's pieces) finish before the next step,
        for th in threading.enumerate():                   # so the same run always sees them ready at the same moment
            if th not in base_threads and th is not threading.current_thread():
                th.join(30.0)
                if th.is_alive():
                    base_threads.add(th)
    SR = pl.SR
    quiet = io.StringIO()
    n_ver = int((prev.get("audio") or {}).get("n", 0)) + 1 if prev else 1
    wav_name = f"{_base(rec, mission, tag)}.{n_ver}.wav"
    wav_tmp = os.path.join(CACHE, wav_name)               # (written in place, playable while it grows)
    sha, frames, audio_t0, peak = hashlib.sha1(), 0, None, 0.0
    k, n_steps = 0, int(round((a_to - sim_start) / STEP))
    warm_from = max(span[0] - 1.0, sim_start - 60.0)
    # before the stretch: the game's state as it stood (events), and the last minute's moments / foresight ticks
    while k < len(ev) and ev[k][0] < warm_from:
        gs.apply(ev[k][1], ev[k][0])
        if rf is not None:
            e_ = ev[k][1]
            if sight is not None:
                sight.event(e_.kind, e_.data, ev[k][0])
            with contextlib.redirect_stdout(quiet):
                rf.event(e_.kind, e_.data, ev[k][0], on=True)
        k += 1
    t = warm_from
    while t < sim_start - 1e-6:
        while k < len(ev) and ev[k][0] <= t:
            gs.apply(ev[k][1], ev[k][0])
            if rf is not None:
                e_ = ev[k][1]
                if sight is not None:
                    sight.event(e_.kind, e_.data, ev[k][0])
                with contextlib.redirect_stdout(quiet):
                    rf.event(e_.kind, e_.data, ev[k][0], on=True)
            k += 1
        if sight is not None:
            sight.tick(t)
        t += STEP
    first_song, last_title, last_say, joins, level = None, None, 0.0, [], []
    blk = (int(STEP * SR) // 10) * 10
    n_audio = sum(1 for i in range(n_steps + 1) if round(sim_start + i * STEP, 2) >= a_from - 1e-6)
    say(range=[round(a_from, 2), round(a_to, 2)], audio={"file": wav_name, "n": n_ver, "sr": SR, "lag": LAG_S, "t0": None,
                                                         "seconds": round(n_audio * blk / SR, 2), "bytes": 44 + n_audio * blk * 4})
    with _StreamWav(wav_tmp, SR, n_audio * blk) as wav:
        g_prev = 1.0
        for i in range(n_steps + 1):
            now = round(sim_start + i * STEP, 2)
            while k < len(ev) and ev[k][0] <= now:
                gs.apply(ev[k][1], ev[k][0])
                if rf is not None:
                    e_ = ev[k][1]
                    if sight is not None:
                        sight.event(e_.kind, e_.data, ev[k][0])
                    with contextlib.redirect_stdout(quiet):
                        rf.event(e_.kind, e_.data, ev[k][0], on=True)
                k += 1
            if rf is not None:
                with contextlib.redirect_stdout(quiet):
                    if sight is not None:
                        sight.tick(now)
                    rf.tick(now, on=True)
            settle()
            if not pl.busy():
                plan.extra_at = None
                if d.net_active and now - d._last_dec < d.EVERY and plan.want(now, d._last_dec):
                    d._last_dec = -1e9
                    plan.extra_at = now
                with contextlib.redirect_stdout(quiet):
                    cue = d.tick(gs.intent(now), now, pl.position())
                if cue is not None:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        pl.play(cue)
                    said = buf.getvalue()
                    quiet.write(said)
                    mv = plan.moves[-1] if plan.moves and abs(plan.moves[-1]["decided"] - now) < 1e-6 else None
                    mm = re.search(r"\[join\].*?(?:moved to the bar at|for the bar at) ([0-9.]+)s", said)
                    if mm and cue.at is not None and mv is not None:        # the switch went to a later bar: so does the landing
                        shift = float(mm.group(1)) - float(cue.at)
                        mv["t"], mv["start"], mv["moved_s"] = round(mv["t"] + shift, 2), round(mv["start"] + shift, 2), round(shift, 2)
                    if "MISSED" in said:
                        joins.append(round(now, 1))
                        if mv is not None:
                            mv["missed"] = True
                    if first_song is None and cue.track is not None:
                        first_song = cue.track.title
                settle()
            tr = pl.now_playing()
            title = tr.title if tr is not None else None
            if title != last_title and title is not None:
                plan.songs.append([round(max(now, a_from) + LAG_S, 2), title])
                last_title = title
            plan.direct(now, d, pl)
            nb, parts_, raw_ = int(STEP * SR) // 10, [], 0.0
            for j_ in range(10):
                with pl._lock:
                    bj = np.asarray(pl._block(nb), np.float32)
                raw_ += float(np.mean(np.square(bj))) if len(bj) else 0.0
                g1 = plan.gain(now + (j_ + 1) * STEP / 10.0)
                if (g_prev != 1.0 or g1 != 1.0) and len(bj):   # the audition's own level (silence, the fallbacks without parts)
                    bj = bj * np.linspace(g_prev, g1, len(bj), dtype=np.float32).reshape((-1,) + (1,) * (bj.ndim - 1))
                g_prev = g1
                parts_.append(bj)
            b = np.concatenate(parts_)
            plan.raw = (plan.raw + [float(np.sqrt(raw_ / 10.0 + 1e-12))])[-15:]
            level.append((round(now + LAG_S, 2), float(np.sqrt(np.mean(np.square(np.asarray(b, np.float32))) + 1e-12)) if len(b) else 0.0))
            if now >= a_from - 1e-6 and i % 5 == 0:
                plan.sample(now, pl, float(np.mean([v for _, v in level[-5:]])))
            if now >= a_from - 1e-6:
                if audio_t0 is None:
                    audio_t0 = now
                    say(audio={"file": wav_name, "n": n_ver, "sr": SR, "lag": LAG_S, "t0": now,
                               "seconds": round(n_audio * blk / SR, 2), "bytes": 44 + n_audio * blk * 4})
                x = np.asarray(b, np.float32)
                if x.ndim == 1:
                    x = np.stack([x, x], 1)
                peak = max(peak, float(np.abs(x).max()) if len(x) else 0.0)
                pcm = (np.clip(x[:, :2], -1.0, 1.0) * 32767.0).astype("<i2")
                wav.write(pcm)
                sha.update(pcm.tobytes())
                frames += len(pcm)
            if time.time() - last_say > 0.3:                # (the page shades the stretch as it fills in)
                last_say = time.time()
                say(phase="playing the mission", pct=round(100.0 * i / max(1, n_steps), 1), t=now, secs=round(time.time() - t_wall))
    errors = int(d.errors)
    in_charge = bool(d.net_active) or bool(plan.decisions)
    d._release()
    for f_ in (ND._NET_RECENT,):
        try:
            os.remove(f_)
        except OSError:
            pass
    plan.finish(level)
    if prev and (prev.get("first_song") != first_song) and lock_until is not None and float(prev.get("sim_start", -1)) == sim_start \
            and prev.get("first_song") is not None:
        plan._break(sim_start, "the opening song was a different one")
    if lock_until is not None and plan.lock["broken_at"] is None:       # stored decisions the replay never came to
        lim = min(lock_until, a_to)
        got = {x["t"] for x in plan.decisions}
        miss = [t_ for t_ in plan.order_t if t_ < lim and t_ not in got]
        if miss:
            plan._break(miss[0], "a stored decision did not happen again")
    wav_path = wav_tmp
    for f in os.listdir(CACHE):                            # older takes of this audition
        m_ = re.match(re.escape(_base(rec, mission, tag)) + r"\.(\d+)\.wav$", f)
        if m_ and int(m_.group(1)) < n_ver:
            try:
                os.remove(os.path.join(CACHE, f))
            except OSError:
                pass
    secs = time.time() - t_wall
    old_audio = prev.get("audio") or {}
    trace = {"v": V, "recording": rec, "mission": int(mission), "tag": tag, "model": model_stamp, "library": lib_stamp, "playlist": playlist,
             "seed": seed, "reseed": reseed, "rerolls": rerolls, "lag": LAG_S, "span": [float(span[0]), float(span[1])],
             "sim_start": sim_start, "sim_end": round(a_to, 2), "range": [round(a_from, 2), round(a_to, 2)],
             "audio": {"file": wav_name, "n": n_ver, "t0": audio_t0, "sr": SR, "seconds": round(frames / SR, 2), "sha1": sha.hexdigest(),
                       "peak": round(peak, 3)},
             "marks_used": orders, "orders_from": "mix" if orders else "none", "n_guesses": md.get("n_guesses", 0), "ignored": ignored, "first_song": first_song, "errors": errors, "in_charge": in_charge,
             "missed_joins": joins,
             "lock": dict(plan.lock, asked_until=None if lock_until is None else round(min(lock_until, 1e12), 2),
                          same_audio_as_before=(old_audio.get("sha1") == sha.hexdigest()) if old_audio else None),
             "results": plan.results, "fallbacks": plan.fallbacks, "vetoes": plan.vetoes, "lanes": _lanes(plan.lane), "moves": sorted(plan.moves, key=lambda m_: m_["t"]), "songs": plan.songs,
             "decisions": plan.decisions,
             "render": {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "secs": round(secs, 1),
                        "minutes_played": round((a_to - sim_start) / 60.0, 2),
                        "secs_per_mission_minute": round(secs / max((a_to - sim_start) / 60.0, 1e-6), 1),
                        "decisions": len(plan.decisions), "extra_decisions": sum(1 for x in plan.decisions if x["extra"])}}
    _jsave(trace_path(rec, mission, tag), trace)
    return summary(trace)


def GR_struct():
    from .nn import gpu_routes as GR
    return GR.struct()


def _lanes(rows) -> dict:
    """The timeline lanes, column by column (0.5 s apart): loudness, melody / bass / drums levels, and the runs of parts."""
    if not rows:
        return {}
    runs = []
    for r in rows:
        if not runs or runs[-1][1] != r[5] or runs[-1][3] != r[7]:
            runs.append([r[0], r[5], r[6], r[7]])
    return {"t0": rows[0][0], "dt": 0.5, "rms": [r[1] for r in rows], "mel": [r[2] for r in rows], "bass": [r[3] for r in rows],
            "drums": [r[4] for r in rows], "parts": [[a, ROLE.get(b, b), UP.get(b, 0), c] for a, b, c, _ in runs]}


def own_moves(trace: dict) -> dict:
    """What it did by itself between the marks: {"n", "song", "jump", "part" (remix), "hit", "vetoes"}."""
    own = [m for m in trace.get("moves") or [] if m.get("by") != "mark"]
    return {"n": len(own), "song": sum(1 for m in own if m["kind"] == "song"), "jump": sum(1 for m in own if m["kind"] == "jump"),
            "part": sum(1 for m in own if m["kind"] == "part"), "hit": sum(1 for m in own if m["kind"] == "hit"),
            "vetoes": len(trace.get("vetoes") or [])}


def summary(trace: dict) -> dict:
    res = trace.get("results") or {}
    rows = []
    for o in trace.get("marks_used") or []:
        r = res.get(o["id"]) or {}
        rows.append({"id": o["id"], "kind": o["kind"], "t": o["t"], "status": r.get("status", "?"),
                     "err": r.get("err"), "what": r.get("text") or r.get("reason"), "note": r.get("note") or "", "grid": r.get("grid")})
    done = [r for r in rows if r["status"] == "done"]
    return {"audio": trace.get("audio"), "range": trace.get("range"), "render": trace.get("render"), "lock": trace.get("lock"),
            "errors": trace.get("errors"), "first_song": trace.get("first_song"), "seed": trace.get("seed"),
            "done": len(done), "failed": len(rows) - len(done), "marks": rows, "own": own_moves(trace),
            "moves_by_net": sum(1 for m in trace.get("moves") or [] if m.get("by") != "mark"),
            "moves_by_mark": sum(1 for m in trace.get("moves") or [] if m.get("by") == "mark")}


# ── for the page (review_server): the stored audition, verdicts, the background job ─────────────────────────
def view(rec: str, mission: int, tag: str = "") -> dict | None:
    """The stored audition without its decision list."""
    tr = _jload(trace_path(rec, mission, tag))
    if not tr:
        return None
    tr = {k: v for k, v in tr.items() if k != "decisions"}
    tr["has_audio"] = os.path.isfile(os.path.join(CACHE, (tr.get("audio") or {}).get("file") or "-"))
    return tr


def audio_path(rec: str, mission: int, tag: str = "") -> str:
    tr = _jload(trace_path(rec, mission, tag)) or {}
    name = os.path.basename((tr.get("audio") or {}).get("file") or "")
    p = os.path.join(CACHE, name)
    if not name.startswith(_base(rec, mission, tag) + ".") or not os.path.isfile(p):
        raise ValueError("no audition audio for this mission yet")
    return p


def live_audio(rec: str, mission: int, tag: str = ""):
    """(path, full size in bytes, still being made?) of the take being made now, from its status file; None if none."""
    st = spot_status(rec, mission) if tag == SPOT else job_status(rec, mission)
    a = st.get("audio") or {}
    name = os.path.basename(a.get("file") or "")
    if not name.startswith(_base(rec, mission, tag) + ".") or not a.get("bytes"):
        return None
    path = os.path.join(CACHE, name)
    return path, int(a["bytes"]), lambda: (spot_status(rec, mission) if tag == SPOT else job_status(rec, mission)).get("state") in ("queued", "rendering")


def load_verdicts(rec: str, mission: int) -> list:
    return (_jload(verdicts_path(rec, mission)) or {}).get("verdicts") or []


def save_verdict(body: dict) -> dict:
    """{"rec", "mission", "mark", "verdict": "yes" | "no" | None}: the user's word on the audition's attempt at one mark.
    What was tried is copied from the stored audition, so the label always describes what was really played."""
    rec, mi, mid = str(body.get("rec") or ""), int(body.get("mission", -1)), str(body.get("mark") or "")
    verdict = body.get("verdict")
    if verdict not in ("yes", "no", None):
        raise ValueError("verdict must be yes or no")
    tr = _jload(trace_path(rec, mi)) or {}
    res = (tr.get("results") or {}).get(mid)
    if not res or res.get("status") != "done":
        raise ValueError("the audition has no attempt for this mark")
    path = verdicts_path(rec, mi)
    d = _jload(path) or {"recording": rec, "mission": mi, "verdicts": []}
    rows = [v for v in d.get("verdicts") or [] if not (v.get("mark") == mid and v.get("attempt") == res.get("attempt"))]
    if verdict is not None:
        rows.append({"mark": mid, "kind": res.get("kind"), "mark_t": res.get("t"), "mark_t_end": res.get("t_end"),
                     "verdict": verdict, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "attempt": res.get("attempt"),
                     "land": res.get("land"), "err": res.get("err"), "rank": res.get("rank"), "of": res.get("of"),
                     "tried": res.get("tried"), "model": tr.get("model"), "seed": tr.get("seed")})
    d["verdicts"] = rows
    _jsave(path, d, indent=1)
    return {"ok": True, "verdicts": rows}


_JOB = {"proc": None, "key": None}


def _game_running() -> bool:
    try:
        import psutil
        return any((p.info.get("name") or "").lower() == "darktide.exe" for p in psutil.process_iter(["name"]))
    except Exception:
        return False


def job_status(rec: str, mission: int) -> dict:
    st = _jload(status_path(rec, mission)) or {"state": "idle"}
    p = _JOB["proc"]
    alive = p is not None and p.poll() is None
    if st.get("state") == "rendering" and not (alive and _JOB["key"] == _base(rec, mission)):
        pid_alive = False
        try:
            import psutil
            pid_alive = bool(st.get("pid")) and psutil.pid_exists(int(st["pid"]))
        except Exception:
            pass
        if not pid_alive:
            st = dict(st, state="error", error="the render stopped without finishing (see cache/mark_audition/*.log)")
    if alive and _JOB["key"] != _base(rec, mission):
        st = dict(st, other=_JOB["key"])
    return st


def start_job(body: dict) -> dict:
    """Start the render as its own low-priority process; one at a time. body: {rec, mission, action: play | reroll_mark |
    reroll_from | fresh, mark, t, whole, force}."""
    rec, mi = str(body.get("rec") or ""), int(body.get("mission", -1))
    key = _base(rec, mi)
    read_marks(rec, mi)
    p = _JOB["proc"]
    if p is not None and p.poll() is None:
        return {"ok": False, "busy": True, "error": "an audition is already being made" + ("" if _JOB["key"] == key else " for another mission")}
    if _game_running() and not body.get("force"):
        return {"ok": False, "game": True, "error": "Darktide is running. Making the audition uses the graphics card, so it waits until the match is over."}
    args = [sys.executable, "-m", "conductor.mark_audition", "render", rec, str(mi)]
    act = body.get("action") or "play"
    if act == "reroll_mark" and body.get("mark"):
        args += ["--reroll-mark", str(body["mark"])[:40]] + (["--random"] if body.get("random") else [])
    elif act == "reroll_from" and body.get("t") is not None:
        args += ["--reroll-from", f"{float(body['t']):.2f}"]
    elif act == "fresh":
        args += ["--fresh"]
    if body.get("whole"):
        args += ["--whole"]
    if body.get("playlist"):
        if str(body["playlist"]) not in playlists():
            raise ValueError("no playlist called " + str(body["playlist"]))
        args += ["--playlist", str(body["playlist"])]
    os.makedirs(CACHE, exist_ok=True)
    _jsave(status_path(rec, mi), {"state": "rendering", "phase": "starting", "pct": 0, "started": time.time(), "pid": None})
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(v, "2")
    for v in ("CONDUCTOR_TRACE", "CONDUCTOR_LIVE_PLAYER", "CONDUCTOR_TIER_TEST"):
        env.pop(v, None)
    log = open(os.path.join(CACHE, key + ".log"), "w", encoding="utf-8")
    _JOB["proc"] = subprocess.Popen(args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=_NOWIN | _LOW)
    _JOB["key"] = key
    return {"ok": True, "pid": _JOB["proc"].pid}


def stop_job() -> dict:
    p = _JOB["proc"]
    if p is not None and p.poll() is None:                 # only the process this server started
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, creationflags=_NOWIN)
    _JOB["proc"] = None
    return {"ok": True}


# ── spot: re-play just the stretch around a mark, as soon as it is put down (2026-12-18 user) ───────────────
# "As soon as I put a mark down, it re-evaluates the whole previous block, so I can hear the result immediately."
# One worker process stays up while the user marks (imports, song libraries, the net's caches stay warm between
# spots) and leaves after SPOT_IDLE_S without a request, which hands its graphics memory back (nn/gpu.py job()).
SPOT = "spot"
SPOT_BEFORE_S, SPOT_AFTER_S = 30.0, 10.0
SPOT_IDLE_S = 300.0
_SPOT = {"proc": None, "n": 0}
SPOT_JOB = os.path.join(CACHE, "spot_job.json")   # the newest request; the worker polls it (a stdin pipe would block the
                                                  # song decoder's subprocess on Windows while a thread waits on the pipe)


def spot_window(rec: str, mission: int, t: float, t_end: float | None = None) -> tuple:
    """(from, to) on the recording clock: the block before the mark (from the previous mark, at most SPOT_BEFORE_S and
    at least 12 s back) up to SPOT_AFTER_S after it (after a stretch's end)."""
    md = read_marks(rec, mission)
    prev = [float(m["t"]) for m in md.get("marks") or [] if m.get("kind") != "wrong" and float(m["t"]) < t - 0.5]
    a = max(t - SPOT_BEFORE_S, min(t - 12.0, max(prev) - 2.0)) if prev else t - SPOT_BEFORE_S
    b = (float(t_end) if t_end is not None else t) + SPOT_AFTER_S
    if t_end is not None:                                  # a stretch: long enough to hear the slow way back in
        b = max(b, float(t_end) + 20.0)
    return round(a, 2), round(b, 2)


def start_spot(body: dict) -> dict:
    """body: {rec, mission, t, t_end?, playlist?, force?}: re-play the block around one mark in the warm worker."""
    rec, mi = str(body.get("rec") or ""), int(body.get("mission", -1))
    t = float(body["t"])
    if _game_running() and not body.get("force"):
        return {"ok": False, "game": True, "error": "Darktide is running, so nothing is re-played until the match is over."}
    pl = str(body.get("playlist") or "")                  # (runs beside a full audition being made: they never wait on each other)
    if pl and pl not in playlists():
        raise ValueError("no playlist called " + pl)
    a, b = spot_window(rec, mi, t, body.get("t_end"))
    w = _SPOT["proc"]
    if w is None or w.poll() is not None:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(v, "2")
        for v in ("CONDUCTOR_TRACE", "CONDUCTOR_LIVE_PLAYER", "CONDUCTOR_TIER_TEST"):
            env.pop(v, None)
        os.makedirs(CACHE, exist_ok=True)
        log = open(os.path.join(CACHE, "spot_worker.log"), "a", encoding="utf-8")
        w = subprocess.Popen([sys.executable, "-m", "conductor.mark_audition", "worker", str(os.getpid())], cwd=HERE, env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=_NOWIN | _LOW)
        _SPOT["proc"] = w
    _SPOT["n"] += 1
    n = _SPOT["n"]
    _jsave(status_path(rec, mi, SPOT), {"state": "queued", "phase": "waiting for the worker", "pct": 0, "n": n, "range": [a, b],
                                         "started": time.time()})
    _jsave(SPOT_JOB, {"rec": rec, "mission": mi, "from": a, "to": b, "playlist": pl, "n": n, "server": os.getpid()})
    return {"ok": True, "n": n, "range": [a, b]}


def spot_status(rec: str, mission: int) -> dict:
    st = _jload(status_path(rec, mission, SPOT)) or {"state": "idle"}
    w = _SPOT["proc"]
    if st.get("state") in ("queued", "rendering") and (w is None or w.poll() is not None):
        st = dict(st, state="error", error="the re-play worker stopped (see cache/mark_audition/spot_worker.log)")
    return st


def stop_spot() -> None:
    w = _SPOT["proc"]
    if w is not None and w.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(w.pid)], capture_output=True, creationflags=_NOWIN)
    _SPOT["proc"] = None


def worker(server_pid: int = 0) -> None:
    """Make the newest request in SPOT_JOB, again and again. Leaves after SPOT_IDLE_S without one, or when the server is gone."""
    import psutil
    from .nn import rollout
    from .nn.gpu import job
    rollout.apply_env(os.path.join("models", "conductor_net.pt"))
    os.environ.setdefault("CONDUCTOR_CRASH_HITS", "1")
    done_n, last = 0, time.time()
    with job("mark audition spots", need_mb=2000):
        while True:
            jb = _jload(SPOT_JOB) or {}
            if int(jb.get("n") or 0) <= done_n or int(jb.get("server") or 0) != server_pid:
                if time.time() - last > SPOT_IDLE_S or (server_pid and not psutil.pid_exists(server_pid)):
                    print("[spot] idle or the server is gone, leaving", flush=True)
                    return
                time.sleep(0.2)
                continue
            done_n, last = int(jb["n"]), time.time()
            rec, mi = jb["rec"], int(jb["mission"])
            sp = status_path(rec, mi, SPOT)
            st = {"state": "rendering", "pid": os.getpid(), "started": time.time(), "n": jb["n"], "range": [jb["from"], jb["to"]]}

            def say(**kw):
                st.update(kw)
                try:
                    _jsave(sp, st)
                except OSError:
                    pass
            say(phase="starting", pct=0)
            try:
                render(rec, mi, t_from=float(jb["from"]), t_to=float(jb["to"]), tag=SPOT, status=say, playlist=jb.get("playlist") or "")
                say(state="done", pct=100, finished=time.time(), secs=round(time.time() - st["started"], 1))
            except Exception as e:
                import traceback
                traceback.print_exc()
                say(state="error", error=str(e) or type(e).__name__)
            print(f"[spot] {rec} m{mi} {jb['from']}-{jb['to']}: {st['state']} in {time.time() - st['started']:.1f} s", flush=True)
            last = time.time()


# ── command line ────────────────────────────────────────────────────────────────────────────────────────────
def main(a: list) -> dict:
    if a and a[0] == "worker":
        worker(int(a[1]) if len(a) > 1 else 0)
        return {}
    if len(a) < 3 or a[0] not in ("render", "check", "show"):
        raise SystemExit(__doc__)
    cmd, rec, mi = a[0], a[1], int(a[2])
    opt = {"--from": None, "--to": None, "--seed": None, "--reroll-mark": None, "--reroll-from": None, "--marks": None,
           "--tag": "", "--model": None, "--playlist": ""}
    flags, i = set(), 3
    while i < len(a):
        if a[i] in opt:
            opt[a[i]] = a[i + 1]
            i += 2
        else:
            flags.add(a[i])
            i += 1
    tag = opt["--tag"] or ""
    if cmd == "show":
        tr = _jload(trace_path(rec, mi, tag))
        if not tr:
            raise SystemExit("no audition stored for this mission")
        return summary(tr)
    from .nn import rollout
    rollout.apply_env(opt["--model"] or os.path.join("models", "conductor_net.pt"))    # the installed net's switches, first
    os.environ.setdefault("CONDUCTOR_CRASH_HITS", "1")     # 2026-12-17: hits are crashes of the song (not in the game yet)
    sp = status_path(rec, mi, tag)
    st = {"state": "rendering", "pid": os.getpid(), "started": time.time()}

    def say(**kw):
        st.update(kw)
        try:
            _jsave(sp, st)
        except OSError:
            pass
    from .nn.gpu import job, free_mb
    say(phase="starting", pct=0, free_mb=free_mb())
    try:
        with job("mark audition", need_mb=2000):
            if cmd == "check":                             # everything replayed from the stored trace: the same audio?
                before = (_jload(trace_path(rec, mi, tag)) or {}).get("audio") or {}
                out = render(rec, mi, whole="--whole" in flags, marks_file=opt["--marks"], tag=tag, status=say, playlist=opt["--playlist"] or "",
                             t_from=float(opt["--from"]) if opt["--from"] else None, t_to=float(opt["--to"]) if opt["--to"] else None)
                out["check"] = {"sha1_before": before.get("sha1"), "sha1_now": out["audio"]["sha1"],
                                "bit_for_bit": bool(before.get("sha1")) and before.get("sha1") == out["audio"]["sha1"]}
            else:
                out = render(rec, mi, t_from=float(opt["--from"]) if opt["--from"] else None,
                             t_to=float(opt["--to"]) if opt["--to"] else None, whole="--whole" in flags,
                             seed=int(opt["--seed"]) if opt["--seed"] else None, reroll_mark=opt["--reroll-mark"],
                             rand="--random" in flags, reroll_from=float(opt["--reroll-from"]) if opt["--reroll-from"] else None,
                             fresh="--fresh" in flags, marks_file=opt["--marks"], tag=tag, status=say, playlist=opt["--playlist"] or "")
        say(state="done", pct=100, finished=time.time())
        return out
    except BaseException as e:
        import traceback
        traceback.print_exc()
        say(state="error", error=str(e) or type(e).__name__)
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(main(sys.argv[1:]), indent=1, default=str))
