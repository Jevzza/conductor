"""Plan C5: the retrained judge (training-only teacher) and its acceptance test. Written 2026-12-19, owner decisions applied.

Everything here is OFF unless CONDUCTOR_JUDGE_V=2 is set by the caller (see `enabled()`); nothing in the live net or in
`decisions._action` changes. The judge gets its own description of a move, `action_v2` (26 columns).

  python -m conductor.nn.judge2 selftest      CPU checks (split, families, leakage, weights)
  python -m conductor.nn.judge2 build         features of every rated clip -> cache/nn/judge2/items.pt  (GPU: the ears student)
  python -m conductor.nn.judge2 accept        THE acceptance test: old recipe vs new recipe, same harness -> cache/nn/judge2/accept.json
  python -m conductor.nn.judge2 reliability   out-of-fold per-family reliability (training bucket only) -> cache/nn/judge2/reliability.json

Recipes (both: JudgeNet 96 wide, 2 layers, 600 steps, trained in this file):
  old  game18 + action31 (16 kind flags) + heard6 + ears48; hard grades 1/.6/0; hard pair targets; moments + the old
       train half's transition pairs (w 0.5). Everything standardised (as the live judge).
  new  game18 + action_v2 (26) + heard6 + ears48; soft grades .86/.58/.17; soft pair targets; + never-used transition
       pairs (w 0.5); graded/all-bad quad options as absolute labels (w 0.25, own bias); family flags blanked on half of
       the rows; ears noise; "was the claimed move heard" head from the songs' own events (w 0.1). Action columns are
       NOT standardised (rare on/off columns would read as 1,000).
No marks, no MERT-fit target, no SeamNet, no songs' own transitions as "good joins" (owner decisions).
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
import sys
import time

import numpy as np

from .seam import HERE
from .decisions import TMAX, TICK, LAYERS, KINDS, TAGS, VAL, DATA, _action, _heard, _game, _num

OUT = os.path.join(HERE, "cache", "nn", "judge2")
ITEMS = os.path.join(OUT, "items.pt")
DEC = 10.0                                    # decision time inside the strip (conductor_net.DEC)
T_LIVE = 76
REV = os.path.join(HERE, "review")


def enabled() -> bool:
    """CONDUCTOR_JUDGE_V=2 (default 1 = today's judge, untouched)."""
    return os.environ.get("CONDUCTOR_JUDGE_V", "1") == "2"


def remap_on() -> bool:
    """CONDUCTOR_JUDGE_REMAP=1: the no-training fallback, see `old_judge_route`."""
    return os.environ.get("CONDUCTOR_JUDGE_REMAP", "0") == "1"


# ── the judge's own description of a move: action_v2 ─────────────────────────────────────────────────────────────
CHAN = ("rhythm", "sparse", "mid", "big", "echo", "old_impact", "hook", "riser", "fill", "tape", "filter", "blend",
        "own_hit", "insert", "music_out")
FAMS = ("keep", "remix", "music_out", "music_back", "song_change", "in_song_jump", "layer", "insert", "unknown")
NCH, NFAM = len(CHAN), len(FAMS)
NA2 = NCH + 2 + NFAM                          # 15 channels + seam + song-change + 9 family flags = 26
_KEYS = dict(LAYERS)
_REMIX_CH = ("rhythm", "sparse", "mid", "big", "echo", "tape", "filter")
_JUMP_KINDS = ("cutmix", "dj", "live", "learned", "learned_live", "learned_long", "quick_as_long")
_REMIX_KINDS = ("stems_follow", "stems_remix_bold", "stems_remix", "microlull_strip")


def _channels(name: str) -> list:
    """Channels a layer name switches on. 'tape stop' is only tape (today's matcher also read its 'stop' as an impact)."""
    nm = (name or "").lower()
    if "tape stop" in nm:
        return ["tape"]
    out = [c for c in CHAN[:12] if c != "old_impact" and any(x in nm for x in _KEYS.get(c, ()))]
    if any(x in nm for x in _KEYS["hit"]):
        out.append("old_impact")
    if any(x in nm for x in ("accent hit", "big hit", "stinger")):
        out.append("own_hit")
    if "insert" in nm:
        out.append("insert")
    if "music out" in nm:
        out.append("music_out")
    return out


def family(route: dict, name: str | None = None) -> str:
    """One of FAMS for a rated option's route (or a candidate move name)."""
    kind, steps = route.get("kind"), route.get("steps")
    opt = ((route.get("option") or "") + " " + (name or "")).lower()
    chs = {c for L in route.get("layers") or [] for c in _channels(L.get("name"))}
    if kind in ("rest", "silent") or "silence" in opt or "stay silent" in opt or "music out" in opt or "music_out" in chs:
        return "music_out"
    if kind == "fade_in":
        return "music_back"
    if steps:
        return "song_change"
    if "insert" in opt or "insert" in chs:
        return "insert"
    if kind == "hit_in" or chs & {"old_impact", "own_hit", "hook", "riser", "fill"}:
        return "layer"
    if kind in _JUMP_KINDS or "blend" in chs:
        return "in_song_jump"
    if kind in _REMIX_KINDS or chs & set(_REMIX_CH):
        return "remix"
    if kind == "keep":
        return "keep"
    return "unknown"


def action_v2(route: dict, seams, T: int = TMAX, name: str | None = None) -> np.ndarray:
    """(T, 26): 15 layer channels | seam | song change | 9 family flags. Built from the same route, seams and move name."""
    a = np.zeros((T, NA2), np.float32)
    t = np.arange(T) * TICK
    for L in route.get("layers") or []:
        on = (t >= _num(L.get("t0")) - 1e-6) & (t < _num(L.get("t1"), 1e9))
        for c in _channels(L.get("name")):
            a[on, CHAN.index(c)] = 1.0
    for s in (seams[1:] if seams else []):
        a[np.abs(t - _num(s)) <= TICK / 2 + 1e-6, NCH] = 1.0
    if route.get("steps"):
        a[:, NCH + 1] = 1.0
    f = family(route, name)
    a[:, NCH + 2 + FAMS.index(f)] = 1.0
    if f == "music_out":
        a[t >= (_num(seams[0], DEC) if seams else DEC) - 1e-6, CHAN.index("music_out")] = 1.0
    return a


FAM_SLICE = slice(NCH + 2, NA2)
KIND_SLICE_OLD = slice(len(LAYERS) + 2, len(LAYERS) + 2 + len(KINDS) + 1)


def move_family(name: str) -> str:
    """Family of a candidate move by its catalogue name (wiring helper for the rendered candidates)."""
    n = name.lower()
    if "music out" in n:
        return "music_out"
    if "insert" in n:
        return "insert"
    if any(x in n for x in ("accent hit", "big hit", "stinger", "riser", "hook", "fill", "hit")):
        return "layer"
    if "song change" in n or "jump point" in n:
        return "song_change" if "song" in n else "in_song_jump"
    if "blend" in n or "own build" in n or "bridge" in n:
        return "in_song_jump"
    if n.strip() == "keep":
        return "keep"
    if any(x in n for x in ("drums", "melody", "beat", "remix", "bass")):
        return "remix"
    return "unknown"


def rel_on() -> bool:
    """CONDUCTOR_JUDGE_RELIABILITY=1: the judge's per-family reliability blend (needs cache/nn/judge2/reliability.json)."""
    return os.environ.get("CONDUCTOR_JUDGE_RELIABILITY", "0") == "1"


def reliability_matrix(cands_rows, path: str | None = None):
    """(R (N, A) float32 reliability of each move's family, K (N,) index of the 'keep' move) for N decisions' candidate lists.
    Candidate = (name, ..., route, ...) as conductor_net builds them. A missing file means r = 1 (no blend)."""
    try:
        rel = json.load(open(path or os.path.join(OUT, "reliability.json"), encoding="utf-8"))
        r_of = {f: float(v["r"]) for f, v in rel.items()}
    except (OSError, ValueError) as ex:
        print(f"[judge2] WARNING: no usable reliability.json ({ex!r}): the reliability blend is a no-op (r = 1)", file=sys.stderr, flush=True)
        r_of = {f: 1.0 for f in FAMS}
    R = np.ones((len(cands_rows), len(cands_rows[0])), np.float32)
    K = np.zeros(len(cands_rows), np.int64)
    for n, cs in enumerate(cands_rows):
        fams = [family(c[2] or {}, c[0]) for c in cs]
        for a, f in enumerate(fams):
            R[n, a] = r_of.get(f, 0.0)
        K[n] = next((a for a, f in enumerate(fams) if f == "keep"), 0)
    return R, K


def reliability_blend(V, R, K):
    """keep's reading + r x (move's reading - keep's reading); r = 0 ties the move with keep. V: (N, A) or (copies, N, A),
    numpy or torch."""
    import torch
    if isinstance(V, torch.Tensor):
        Rt = torch.as_tensor(R, dtype=torch.float32)
        keep = V.float()[..., torch.arange(V.shape[-2]), torch.as_tensor(K)][..., None]
        return (keep + Rt * (V.float() - keep)).to(V.dtype)
    keep = V[..., np.arange(V.shape[-2]), K][..., None]
    return (keep + R * (V - keep)).astype(V.dtype)


def judge_action(A):
    """The judge's own copy of an action block (..., 31+ cols starting at the game columns' end is NOT assumed: pass the
    action block itself). With CONDUCTOR_JUDGE_REMAP=1 the 'silent' kind flag is read as 'rest'; the net's input is untouched
    (returns the same tensor when off, a clone when on)."""
    if not remap_on():
        return A
    i0 = len(LAYERS) + 2
    B = A.clone()
    B[..., i0 + KINDS.index("rest")] = B[..., i0 + KINDS.index("rest")].maximum(B[..., i0 + KINDS.index("silent")])
    B[..., i0 + KINDS.index("silent")] = 0
    return B


def old_judge_route(route: dict) -> dict:
    """No-training fallback (CONDUCTOR_JUDGE_REMAP=1): the OLD judge is told 'music out' is `rest` (a fade to silence it
    rated Bad), not `silent` (which it loved)."""
    r = dict(route)
    if r.get("kind") == "silent":
        r["kind"] = "rest"
    return r


# ── the rated data: sets, lineage groups, buckets ───────────────────────────────────────────────────────────────
GR = {"good": 2, "close": 1, "bad": 0}
_half = lambda i: "test" if (i * 2654435761 % 2 ** 32) % 2 else "train"      # transition_test.half (frozen, copied)
_ex = lambda c: os.path.exists(os.path.join(REV, c))


def _stale_before() -> int:
    return int(re.search(r"STALE_HOW_BEFORE\s*=\s*(\d+)", open(os.path.join(HERE, "conductor", "ab.py"), encoding="utf-8").read()).group(1))


def _stale(qid) -> bool:
    m = re.match(r"h(\d+)_", qid or "")
    return bool(m) and int(m.group(1)) < _stale_before()


def read_sets() -> list:
    """Every labelled transition set with its clips on disk (quads: forced / graded / all-bad; A/B pairs, also the 221
    the old build lost because `unsure` is a model score gap). Each option carries what the judge input needs."""
    ans = json.load(open(os.path.join(REV, "ab", "answers.json"), encoding="utf-8"))
    faulty = {q: set(v["options"]) for q, v in json.load(open(os.path.join(REV, "ab", "faulty.json"), encoding="utf-8")).items()}
    sets, cur = [], 0
    known = ("Calm", "Fight", "Horde", "Boss")
    for n, a in enumerate(ans):
        ctx = (a.get("quad") or a.get("pair") or {}).get("context") or ""
        if any(t.strip() not in known for t in ctx.replace("\u2192", "->").split("->")):
            continue                                     # e.g. 'loading -> Calm': no game strip can be made (old build skipped it too)
        if a.get("kind") == "quad":
            q = a["quad"]
            if not all(_ex(c) for c in q["clips"]) or len(q.get("seams") or []) < len(q["options"]):
                continue
            s = {"n": n, "id": q["id"], "type": "quad", "clips": list(q["clips"]), "rep": q.get("repeat_of"),
                 "regrade": bool(q.get("regrade")), "ctx": q["context"], "faulty": faulty.get(q["id"], set()),
                 "stale": _stale(q["id"]), "cur": None,
                 "opts": [{"o": o, "seam": [float(x) for x in sm]} for o, sm in zip(q["options"], q["seams"])],
                 "key": [(o.get("a"), o.get("b"), round(float(o.get("t_out") or 0), 1), round(float(o.get("t_in") or 0), 1),
                          json.dumps(o.get("steps"), sort_keys=True)) for o in q["options"]]}
            if a.get("best") not in (None, "None"):
                b, w = int(a["best"]), (int(a["worst"]) if a.get("worst") not in (None, "None") else None)
                s["label"] = "forced"
                s["pairs"] = [(b, j) for j in range(len(q["options"])) if j != b] + (
                    [(j, w) for j in range(len(q["options"])) if j not in (b, w)] if w is not None else [])
                s["cur"] = cur
                cur += 1
            elif isinstance(a.get("verdict"), dict) and a["verdict"]:
                g = {int(k): GR[v] for k, v in a["verdict"].items() if v in GR}
                s["label"], s["grade"] = "graded", g
                s["pairs"] = [(x, y) for x in g for y in g if g[x] > g[y]]
            elif a.get("all") in ("bad", "good"):
                s["label"], s["pairs"] = "all_" + a["all"], []
            else:
                continue
            sets.append(s)
        elif a.get("kind") is None:
            p = a["pair"]
            if not (_ex(p["clip_a"]) and _ex(p["clip_b"])):
                continue
            s = {"n": n, "id": p["id"], "type": "pair", "clips": [p["clip_a"], p["clip_b"]], "rep": None, "regrade": False,
                 "ctx": p["context"], "faulty": set(), "stale": False, "cur": None,
                 "opts": [{"o": p["a"], "seam": [float(p.get("seam") or 6)]}, {"o": p["b"], "seam": [float(p.get("seam") or 6)]}],
                 "key": [(o.get("a"), o.get("b"), round(float(o.get("t_out") or 0), 1), round(float(o.get("t_in") or 0), 1),
                          json.dumps(o.get("steps"), sort_keys=True)) for o in (p["a"], p["b"])]}
            if a.get("choice") in ("a", "b"):
                s["label"], s["pairs"] = "ab", [(0, 1) if a["choice"] == "a" else (1, 0)]
                if not p.get("unsure"):
                    s["cur"] = cur
                    cur += 1
            elif a.get("choice") in ("both_bad", "both_good"):
                s["label"], s["pairs"] = a["choice"], []
            else:
                continue
            sets.append(s)
    return sets


def lineage(sets: list) -> dict:
    """{set id: group id}: sets linked by repeat_of, a shared clip file or an identical option."""
    par = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for s in sets:
        find(("s", s["id"]))
        if s["rep"]:
            par[find(("s", s["id"]))] = find(("s", s["rep"]))
        for c in s["clips"]:
            par[find(("s", s["id"]))] = find(("c", c))
        for o in s["key"]:
            par[find(("s", s["id"]))] = find(("o", o))
    return {s["id"]: find(("s", s["id"])) for s in sets}


def split_transitions(sets: list) -> dict:
    """Frozen by id, never by list position. Returns {bucket: [set ids]}, exam pairs, training pairs and labels.

    GATE       lineage groups touching today's test half -> exam (latest answers; leaked / stale / faulty / blind repeat /
               later-graded-equal / reversed pairs left out)
    OLDTRAIN   groups only in today's train half -> training (old recipe uses these only)
    NEW-train / NEW-exam   the rest, split 50/50 by sha1 of the group's first set id (A/B answers half and half)
    """
    gid = lineage(sets)
    grp = collections.defaultdict(list)
    for s in sets:
        grp[gid[s["id"]]].append(s)
    bucket = {}
    for g, ss in grp.items():
        hv = {_half(s["cur"]) for s in ss if s["cur"] is not None}
        bucket[g] = "GATE" if "test" in hv else "OLDTRAIN" if "train" in hv else "NEW"
    h = lambda g: int(hashlib.sha1(("c5|" + sorted(s["id"] for s in grp[g])[0]).encode()).hexdigest(), 16) % 2
    for g in grp:
        if bucket[g] == "NEW":
            bucket[g] = "NEW-exam" if h(g) else "NEW-train"
    replaced = {s["rep"] for s in sets if s["regrade"] and s["label"] == "graded"}
    by_id = {s["id"]: s for s in sets}
    confirmed = {s["id"] for s in sets if s["rep"] and not s["regrade"]} | {s["rep"] for s in sets if s["rep"] and not s["regrade"]}
    clean = lambda s: [p for p in s["pairs"] if p[0] not in s["faulty"] and p[1] not in s["faulty"]]
    pairs = []                       # training pairs: dict(set, a, b, target-kind)
    absl = []                        # absolute labels from graded / all-bad sets: dict(set, opt, y)
    exam = []                        # dict(set, a, b, group, part)
    for s in sets:
        b = bucket[gid[s["id"]]]
        if s["id"] in replaced or s["stale"] or b == "GATE" or b == "NEW-exam":
            continue
        for a_, b_ in clean(s):
            if s["label"] == "forced":
                tk = "forced_confirmed" if s["id"] in confirmed else "forced"
            elif s["label"] == "graded":
                tk = "step2" if s["grade"][a_] - s["grade"][b_] >= 2 else "step1"
            else:
                tk = "ab"
            pairs.append({"set": s["id"], "a": a_, "b": b_, "kind": tk, "bucket": b})
        if s["label"] == "graded":
            absl += [{"set": s["id"], "opt": k, "y": {2: 0.86, 1: 0.58, 0: 0.17}[v]} for k, v in s["grade"].items() if k not in s["faulty"]]
        elif s["label"] in ("all_bad", "both_bad"):
            absl += [{"set": s["id"], "opt": k, "y": 0.17} for k in range(len(s["opts"])) if k not in s["faulty"]]
        elif s["label"] in ("all_good", "both_good"):
            absl += [{"set": s["id"], "opt": k, "y": 0.86} for k in range(len(s["opts"])) if k not in s["faulty"]]
    # exam: NEW-exam sets, and the gate's own test half under the rater's latest answers
    for s in sets:
        if s["id"] in replaced or s["stale"]:
            continue
        if bucket[gid[s["id"]]] == "NEW-exam":
            for a_, b_ in clean(s):
                exam.append({"set": s["id"], "a": a_, "b": b_, "group": gid[s["id"]], "part": "new-exam"})
    regr_of = {s["rep"]: s for s in sets if s["regrade"] and s["label"] == "graded"}
    clip_half = collections.defaultdict(set)
    for s in sets:
        if s["cur"] is not None:
            for c in s["clips"]:
                clip_half[c].add(_half(s["cur"]))
    drop = collections.Counter()
    for s in sets:
        if s["cur"] is None or _half(s["cur"]) != "test":
            continue
        for a_, b_ in s["pairs"]:
            if "train" in clip_half[s["clips"][a_]] and "train" in clip_half[s["clips"][b_]]:
                drop["leaked"] += 1
                continue
            if s["stale"]:
                drop["stale"] += 1
                continue
            if a_ in s["faulty"] or b_ in s["faulty"]:
                drop["faulty"] += 1
                continue
            if s["rep"] and not s["regrade"]:
                drop["blind repeat"] += 1
                continue
            rg = regr_of.get(s["id"])
            if rg is not None:
                def gr(k):
                    c = s["clips"][k]
                    if c in rg["clips"]:
                        return rg["grade"].get(rg["clips"].index(c))
                    return rg["grade"].get(rg["key"].index(s["key"][k])) if s["key"][k] in rg["key"] else None
                ga, gb = gr(a_), gr(b_)
                if ga is None or gb is None or ga == gb:
                    drop["regrade unmatched/equal"] += 1
                    continue
                if ga < gb:
                    drop["regrade reversed"] += 1
                    continue
            exam.append({"set": s["id"], "a": a_, "b": b_, "group": gid[s["id"]], "part": "gate-trans"})
    return {"bucket": {s["id"]: bucket[gid[s["id"]]] for s in sets}, "group": gid, "train_pairs": pairs, "abs": absl,
            "exam": exam, "dropped_gate_pairs": dict(drop)}


# ── features ────────────────────────────────────────────────────────────────────────────────────────────────────
FEATS_IN = (18, len(LAYERS) + 2 + len(KINDS) + 1, NA2, 6, 48)       # game, action_old (31), action_v2 (26), heard, ears


def _context_game(ctx: str):
    S = {"Calm": 0, "Fight": 1, "Horde": 2, "Boss": 3}
    FEEL = {"Calm": (0.05, 0.0, 0.1), "Fight": (0.35, 0.4, 0.5), "Horde": (1.0, 1.2, 0.9), "Boss": (0.7, 0.8, 1.0)}
    a, b = [s.strip() for s in ctx.replace("→", "->").split("->")]
    g = np.zeros((TMAX, 18), np.float32)
    d = int(DEC / TICK) - 1
    for i in range(T_LIVE):
        s = a if i < d else b
        g[i, S[s]] = g[i, 5 + S[s]] = 1.0
        g[i, 10], g[i, 12], g[i, 13] = FEEL[s]
        g[i, 11] = 1.0
        g[i, 14], g[i, 15], g[i, 16] = FEEL[s][2], 1.0, FEEL[s][2]
    return g


def _moments_walk():
    """The decisions.build walk with the route json: [(moment key, option idx, clip path, route, seams, kind, strip, gate info)]."""
    ans = json.load(open(os.path.join(REV, "ab", "answers.json"), encoding="utf-8"))
    out = []
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        mo = a["moment"]
        sp = os.path.join(REV, mo.get("strip") or "")
        if not os.path.exists(sp):
            continue
        strip = json.load(open(sp, encoding="utf-8"))
        if min(TMAX, len(strip.get("t") or [])) < 10:
            continue
        for k, clip in enumerate(mo.get("clips") or []):
            if (a.get("verdict") or {}).get(str(k)) not in VAL:
                continue
            cp = os.path.join(REV, clip)
            jp = cp[:-4] + ".json"
            if not (os.path.exists(cp) and os.path.exists(jp)):
                continue
            d = json.load(open(jp, encoding="utf-8"))
            out.append({"mid": mo["id"] + "|" + str(n), "src": mo.get("src"), "t": float(mo.get("game_t") or 0),
                        "route": d.get("route") or {}, "seams": d.get("seams") or [], "layers": d.get("layers")})
    return out


def build_items() -> dict:
    """Features of every option of every rated moment and transition set -> items.pt (GPU only for the ears student)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from .mert_student import load_student, _clip_mel, FEATS
    os.makedirs(OUT, exist_ok=True)
    D = torch.load(DATA, weights_only=False)
    SF = torch.load(FEATS, weights_only=False)
    walk = _moments_walk()
    assert [w["mid"] for w in walk] == list(D["moment"]), "moment walk does not match decisions.pt"
    nm = len(walk)
    meta = [{"kind": "moment", "moment": w["mid"], "src": w["src"], "t": w["t"]} for w in walk]
    G = [D["x"][i, :, :18].numpy() for i in range(nm)]
    AO = [D["x"][i, :, 18:18 + FEATS_IN[1]].numpy() for i in range(nm)]
    H = [D["x"][i, :, 18 + FEATS_IN[1]:].numpy() for i in range(nm)]
    E = [SF["moments"][i].float().numpy() * D["mask"][i].numpy()[:, None] for i in range(nm)]
    M = [D["mask"][i].numpy() for i in range(nm)]
    A2 = []
    for w in walk:
        r = dict(w["route"])
        if w["layers"] and not r.get("layers"):
            r["layers"] = w["layers"]
        A2.append(action_v2(r, w["seams"], TMAX))
    fam = [family(dict(w["route"], layers=w["route"].get("layers") or w["layers"])) for w in walk]
    sets = read_sets()
    sp = split_transitions(sets)
    # transition options
    keyed, jobs = {}, []
    k_of = lambda seams: int(round((DEC - seams[0]) / TICK))
    for s in sets:
        for k, ob in enumerate(s["opts"]):
            kk = k_of(ob["seam"])
            jobs.append((s["id"], k, os.path.join(REV, s["clips"][k]), kk))
    uniq = sorted({(p, kk) for _, _, p, kk in jobs})
    print(f"{len(sets)} sets, {len(jobs)} options, {len(uniq)} unique clips", flush=True)

    def heard(pk):
        p, kk = pk
        h = _heard(p, TMAX)
        return np.concatenate([np.zeros((kk, 6), np.float32), h[:TMAX - kk]]) if kk >= 0 else np.concatenate([h[-kk:], np.zeros((-kk, 6), np.float32)])
    t0 = time.time()
    with ThreadPoolExecutor(3) as ex:
        hs = list(ex.map(heard, uniq))
    print(f"heard done {time.time() - t0:.0f}s", flush=True)
    net, xmu, xsd = load_student()
    ears = []
    with torch.no_grad():
        for i in range(0, len(uniq), 32):
            x = torch.stack([_clip_mel(p, TMAX, kk) for p, kk in uniq[i:i + 32]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ears.append(net((x - xmu) / xsd).float().cpu())
        sil = torch.full((1, 80, TMAX * 16), float(np.log(1e-4)), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            silence_ears = net((sil - xmu) / xsd).float().cpu()[0, TMAX // 2]
    ears = torch.cat(ears)
    ix = {u: i for i, u in enumerate(uniq)}
    sidx = {s["id"]: s for s in sets}
    tmap = {}
    for sid, k, p, kk in jobs:
        s = sidx[sid]
        ob = s["opts"][k]
        off = DEC - ob["seam"][0]
        o = ob["o"]
        route = {"steps": o.get("steps") or ([{"b": o["b"]}] if o.get("b") and o.get("b") != o.get("a") else [])}
        seams = [x + off for x in ob["seam"]]
        tmap[(sid, k)] = len(G)
        meta.append({"kind": "trans", "set": sid, "opt": k})
        G.append(_context_game(s["ctx"]))
        AO.append(_action(route, seams, "", TMAX))
        A2.append(action_v2(route, seams, TMAX))
        fam.append(family(route))
        hh = hs[ix[(p, kk)]]
        H.append(hh)
        E.append(ears[ix[(p, kk)]].numpy())
        m = np.zeros(TMAX, bool)
        m[:T_LIVE] = True
        M.append(m)
        E[-1] = E[-1] * m[:, None]
    f32 = lambda L: torch.tensor(np.stack(L), dtype=torch.float32)
    d = {"game": f32(G), "act_old": f32(AO), "act_v2": f32(A2), "heard": f32(H), "ears": f32(E), "mask": torch.tensor(np.stack(M)),
         "fam": fam, "meta": meta, "n_moments": nm, "tmap": tmap, "silence_ears": silence_ears,
         "y": D["y"].clone(), "tags": D["tags"].clone(), "moment": list(D["moment"])}
    torch.save(d, ITEMS)
    return {"items": len(G), "moments": nm, "transition options": len(G) - nm, "families": dict(collections.Counter(fam))}


# ── the net and the fit ─────────────────────────────────────────────────────────────────────────────────────────
def net2(F: int, d: int = 96):
    """decisions.net plus a third head (was the claimed move heard)."""
    import torch
    import torch.nn as nn

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(0.2))
            self.conv = nn.Conv1d(d, d, 5, padding=2)
            self.pos = nn.Parameter(torch.zeros(1, TMAX, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.2, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.att, self.v, self.t, self.h = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, len(TAGS)), nn.Linear(d, 1)
            self.bias_abs = nn.Parameter(torch.zeros(1))       # offset for the quad-derived absolute labels (own base rate)

        def forward(self, x, m):
            h = self.inp(x)
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
            h = self.tf(h + self.pos, src_key_padding_mask=~m)
            w = self.att(h).squeeze(-1).masked_fill(~m, -1e4)
            z = (torch.softmax(w, 1)[..., None] * h).sum(1)
            return self.v(z).squeeze(-1), self.t(z), self.h(z).squeeze(-1)
    return Judge()


def heard_bank(n_pos: int = 5000, seed: int = 0):
    """Windows from the songs' own events for the 'was the claimed move heard' head. Returns arrays
    (ears (N,96,48), chan (N,) claimed channel index, fam (N,), on (N,2) claimed tick range, y (N,))."""
    import pickle
    import torch
    ev = pickle.load(open(os.path.join(HERE, "cache", "nn", "song_events.pkl"), "rb"))
    lib = torch.load(os.path.join(HERE, "cache", "nn", "mert_lib.pt"), weights_only=False)
    claim = {"impact": ("own_hit", "layer"), "riser": ("riser", "layer"), "fill": ("fill", "layer"),
             "drums out": ("sparse", "remix"), "bass out": ("sparse", "remix"), "melody out": ("sparse", "remix")}
    rng = np.random.default_rng(seed)
    spans = []
    for k, v in ev.items():
        if k in lib and lib[k].shape[0] >= TMAX + 2:
            for s in v["spans"]:
                if s[2] in claim:
                    spans.append((k, s[2], float(s[0]), float(s[1])))
    pick = rng.permutation(len(spans))[:n_pos]
    E, C, F, ON, Y = [], [], [], [], []
    for i in pick:
        k, ty, a, b = spans[i]
        T = lib[k].shape[0]
        ta, tb = int(a / TICK), max(int(a / TICK) + 2, int(b / TICK))
        ln = min(tb - ta, 40)
        s0 = int(np.clip(ta - rng.integers(10, 60), 0, T - TMAX))
        ta2 = ta - s0
        if not (0 <= ta2 < TMAX - 2):
            continue
        for neg in (0, 1):
            if neg:
                for _ in range(8):                            # a claimed range with no event of the type near it
                    q = int(rng.integers(0, TMAX - ln - 1))
                    t_abs = (s0 + q) * TICK
                    if not any(sp[0] == k and sp[1] == ty and abs(sp[2] - t_abs) < 3.0 for sp in spans if sp[0] == k):
                        break
                else:
                    continue
                st = q
            else:
                st = ta2
            E.append(lib[k][s0:s0 + TMAX].float().numpy())
            C.append(CHAN.index(claim[ty][0]))
            F.append(FAMS.index(claim[ty][1]))
            ON.append((st, min(TMAX, st + ln)))
            Y.append(1.0 - neg)
    return (torch.tensor(np.stack(E)), torch.tensor(C), torch.tensor(F), torch.tensor(ON), torch.tensor(Y))


class Fit:
    """One trained recipe: .models (copies), standardisation, and scoring of items by index."""


def make_X(d: dict, recipe: str):
    """(N, T, F) judge input for every item, one recipe."""
    import torch
    act = d["act_old"] if recipe == "old" else d["act_v2"]
    return torch.cat([d["game"], act, d["heard"], d["ears"]], -1)


def fit(d: dict, recipe: str, train: dict, seed: int, steps: int = 600, batch: int = 256, bank=None):
    """Train one copy. train: moments (idx list), mpairs [(a, b, kind)], tpairs [(a, b, kind)], absl [(idx, y)]."""
    import torch
    torch.manual_seed(seed)
    new = recipe == "new"
    X = make_X(d, recipe).cuda()
    M = d["mask"].cuda()
    ncol = X.shape[-1]
    a0 = FEATS_IN[0]
    na = FEATS_IN[1] if recipe == "old" else NA2
    fam_cols = slice(a0 + NCH + 2, a0 + NA2) if new else None
    ears_cols = slice(ncol - 48, ncol)
    rows = torch.tensor(sorted(set(train["moments"]) | {i for p in train["tpairs"] for i in p[:2]} | {i for i, _ in train["absl"]}),
                        device="cuda")
    mu = X[rows][M[rows]].mean(0)
    sd = X[rows][M[rows]].std(0) + 1e-3
    if new:
        mu[a0:a0 + na], sd[a0:a0 + na] = 0.0, 1.0                   # on/off move columns are not standardised
    bank_x = bank_m = bank_y = None
    if new and bank is not None:
        E, C, Fm, ON, Yb = (t.cuda() for t in bank)
        Nb = len(E)
        bx = torch.zeros(Nb, TMAX, ncol, device="cuda")
        bx[:, :, :a0] = mu[:a0]                                   # game: the average strip (standardises to 0)
        bx[:, :, a0 + na:a0 + na + 6] = mu[a0 + na:a0 + na + 6]   # heard: the average, with the audio flag on
        bx[:, :, a0 + na + 5] = 1.0
        bx[:, :, ears_cols] = E
        ar0 = torch.arange(TMAX, device="cuda")
        on = ((ar0[None] >= ON[:, :1]) & (ar0[None] < ON[:, 1:])).float()
        rr = torch.arange(Nb, device="cuda")
        bx[rr[:, None], ar0[None], (a0 + C)[:, None].expand(-1, TMAX)] = on
        bx[rr, :, a0 + NCH + 2 + Fm] = 1.0
        bank_x = (bx - mu) / sd
        bank_m = torch.ones(Nb, TMAX, dtype=torch.bool, device="cuda")
        bank_y = Yb
    Xn = (X - mu) / sd * M[..., None]
    mdl = net2(ncol).cuda()
    opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    y_all = d["y_soft"].cuda() if new else d["y"].cuda()
    tags = d["tags"].cuda()
    mom = torch.tensor(train["moments"], device="cuda")
    P = lambda L, soft: torch.tensor([(a, b, soft[k]) for a, b, k in L] or [(0, 0, 0.5)], dtype=torch.float32, device="cuda")
    SOFT = {"good_bad": 0.91, "step": 0.79, "forced_confirmed": 0.87, "forced": 0.75, "ab": 0.75, "step2": 0.91, "step1": 0.79}
    HARD = collections.defaultdict(lambda: 1.0)
    mp, tp = P(train["mpairs"], SOFT if new else HARD), P(train["tpairs"], SOFT if new else HARD)
    ab_idx = torch.tensor([i for i, _ in train["absl"]] or [0], device="cuda")
    ab_y = torch.tensor([y for _, y in train["absl"]] or [0.5], device="cuda")
    ar_t = torch.arange(TMAX, device="cuda")
    nb = batch // 2
    for step in range(steps):
        b = mom[torch.randint(len(mom), (batch,), device="cuda")]
        pm = mp[torch.randint(len(mp), (nb,), device="cuda")]
        pt = tp[torch.randint(len(tp), (nb,), device="cuda")]
        idx = [b, pm[:, 0].long(), pm[:, 1].long(), pt[:, 0].long(), pt[:, 1].long()]
        if new:
            ia = torch.randint(len(ab_idx), (64,), device="cuda")
            idx.append(ab_idx[ia])
        idx = torch.cat(idx)
        x = Xn[idx].clone()
        mi = M[idx]
        if new:
            sc = torch.rand(len(idx), 1, 1, device="cuda") * 0.69                      # ears render noise, 0-1x of the measured gap
            x[..., ears_cols] = x[..., ears_cols] + torch.randn_like(x[..., ears_cols]) * sc * mi[..., None]
            blank = torch.rand(len(idx), device="cuda") < 0.5                           # family flags unseen on half the rows
            x[blank, :, fam_cols] = (0.0 - mu[fam_cols]) / sd[fam_cols] * mi[blank][..., None]
            if bank_x is not None:
                j = torch.randint(len(bank_x), (64,), device="cuda")
                x = torch.cat([x, bank_x[j]])
                mi = torch.cat([mi, bank_m[j]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, t, hh = mdl(x, mi)
        v, t, hh = v.float(), t.float(), hh.float()
        o = 0
        vb = v[:batch]; o = batch
        vma, vmb = v[o:o + nb], v[o + nb:o + 2 * nb]; o += 2 * nb
        vta, vtb = v[o:o + nb], v[o + nb:o + 2 * nb]; o += 2 * nb
        loss = bce(vb, y_all[b]) + 0.5 * bce(t[:batch], tags[b])
        loss = loss + (bce(vma - vmb, pm[:, 2], reduction="none")).mean() + 0.5 * bce(vta - vtb, pt[:, 2])
        if new:
            vab = v[o:o + 64] + mdl.bias_abs
            loss = loss + 0.25 * bce(vab, ab_y[ia])
            if bank_x is not None:
                loss = loss + 0.1 * bce(hh[len(idx):], bank_y[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    mdl.eval()
    return mdl, mu, sd


def score(models, d, recipe: str, idx=None, X=None, M=None):
    """Mean P(good) over the copies, one number per item (or per row of X)."""
    import torch
    X = make_X(d, recipe) if X is None else X
    M = d["mask"] if M is None else M
    idx = torch.arange(len(X)) if idx is None else torch.as_tensor(idx)
    out = []
    with torch.no_grad():
        for mdl, mu, sd in models:
            ss = []
            for k in range(0, len(idx), 256):
                j = idx[k:k + 256]
                x, m = X[j].cuda(), M[j].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ss.append(torch.sigmoid(mdl((x - mu) / sd * m[..., None], m)[0].float()).cpu())
            out.append(torch.cat(ss))
    return torch.stack(out).mean(0).numpy()


# ── training / exam material ────────────────────────────────────────────────────────────────────────────────────
def gate_moments(d) -> set:
    """conductor_net's seed-17 split: the 40 held-out moments (never trained on)."""
    y = d["y"].numpy()
    by = {}
    for i, mo in enumerate(d["moment"]):
        by.setdefault(mo, []).append(i)
    g = sorted(mo for mo, ids in by.items() if len(ids) >= 2 and np.ptp(y[ids]) > 0.1)
    random.Random(17).shuffle(g)
    return set(g[: int(len(g) * 0.3)])


def material(d: dict) -> dict:
    sets = read_sets()
    sp = split_transitions(sets)
    tm = d["tmap"]
    y = d["y"].numpy()
    d["y_soft"] = torch_t(np.where(y >= 0.99, 0.86, np.where(y >= 0.5, 0.58, 0.17)))
    gm = gate_moments(d)
    by = {}
    for i, mo in enumerate(d["moment"]):
        by.setdefault(mo, []).append(i)
    mtrain = [i for mo, ids in by.items() if mo not in gm for i in ids]
    step = lambda a, b: "good_bad" if y[a] - y[b] > 0.9 else "step"
    mpairs = [(a, b, step(a, b)) for mo, ids in by.items() if mo not in gm for a in ids for b in ids if y[a] > y[b] + 0.3]
    exam_m = [{"a": a, "b": b, "cluster": str(mo), "part": "gate-moments"} for mo in gm for a in by[mo] for b in by[mo] if y[a] > y[b] + 0.3]
    tp = [(tm[(p["set"], p["a"])], tm[(p["set"], p["b"])], p["kind"], p["bucket"]) for p in sp["train_pairs"]]
    exam_t = [{"a": tm[(e["set"], e["a"])], "b": tm[(e["set"], e["b"])], "cluster": str(e["group"]), "part": e["part"]} for e in sp["exam"]]
    absl = [(tm[(a["set"], a["opt"])], a["y"]) for a in sp["abs"]]
    return {"moments": mtrain, "mpairs": mpairs, "tpairs_all": tp, "absl": absl, "exam": exam_m + exam_t, "gate_moments": gm,
            "by": by, "split": sp}


def torch_t(a):
    import torch
    return torch.tensor(a, dtype=torch.float32)


def train_view(mat: dict, recipe: str) -> dict:
    """Old recipe: the old train half's pairs only (hard). New: also the never-used pairs, graded + all-bad options."""
    tp = [(a, b, k) for a, b, k, bk in mat["tpairs_all"] if recipe == "new" or bk == "OLDTRAIN"]
    return {"moments": mat["moments"], "mpairs": mat["mpairs"], "tpairs": tp, "absl": mat["absl"] if recipe == "new" else []}


def ensemble(d, mat, recipe, ens: int, copies: int = 5, bank=None, steps: int = 600):
    from .gpu import release
    tv = train_view(mat, recipe)
    out = []
    for c in range(copies):
        out.append(fit(d, recipe, tv, seed=1000 * ens + c, steps=steps, bank=bank))
    return out


def pair_correct(s, exam) -> np.ndarray:
    return np.array([1.0 if s[e["a"]] > s[e["b"]] else 0.5 if s[e["a"]] == s[e["b"]] else 0.0 for e in exam])


def boot_diff(cor_new, cor_old, clusters, n=4000, seed=0):
    """Cluster bootstrap: mean accuracy of each, and their paired difference, with 95 % intervals."""
    rng = np.random.default_rng(seed)
    cl = sorted(set(clusters))
    ix = {c: np.where(np.array(clusters) == c)[0] for c in cl}
    sn = np.array([cor_new[ix[c]].sum() for c in cl]); so = np.array([cor_old[ix[c]].sum() for c in cl])
    ns = np.array([len(ix[c]) for c in cl])
    res = []
    for _ in range(n):
        j = rng.integers(0, len(cl), len(cl))
        t = ns[j].sum()
        res.append((sn[j].sum() / t, so[j].sum() / t))
    r = np.array(res)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"new": float(cor_new.mean()), "new_95": q(r[:, 0]), "old": float(cor_old.mean()), "old_95": q(r[:, 1]),
            "diff": float(cor_new.mean() - cor_old.mean()), "diff_95": q(r[:, 0] - r[:, 1])}


# ── acceptance ──────────────────────────────────────────────────────────────────────────────────────────────────
NOT_WORSE_MARGIN = -0.03          # fixed before the exam was opened: not worse = lower 95 % bound of the paired diff >= -3 points


def _swap(d, recipe, models, exam):
    """Flag-swap probe: swap the family flags (new) / kind flags (old) between the two options of each exam pair."""
    import torch
    X = make_X(d, recipe).clone()
    a0 = FEATS_IN[0]
    cols = slice(a0 + NCH + 2, a0 + NA2) if recipe == "new" else slice(a0 + KIND_SLICE_OLD.start, a0 + KIND_SLICE_OLD.stop)
    s0 = score(models, d, recipe, X=X)
    ia = torch.tensor([e["a"] for e in exam]); ib = torch.tensor([e["b"] for e in exam])
    Xa, Xb = X[ia].clone(), X[ib].clone()
    Xa[:, :, cols], Xb[:, :, cols] = X[ib][:, :, cols], X[ia][:, :, cols]
    Ma, Mb = d["mask"][ia], d["mask"][ib]
    sa, sb = score(models, d, recipe, X=Xa, M=Ma), score(models, d, recipe, X=Xb, M=Mb)
    flip = np.mean([(s0[e["a"]] > s0[e["b"]]) != (sa[j] > sb[j]) for j, e in enumerate(exam)])
    # force "music out" on every option
    Xf = X.clone()
    if recipe == "new":
        Xf[:, :, cols] = 0
        Xf[:, :, a0 + NCH + 2 + FAMS.index("music_out")] = 1.0
    else:
        Xf[:, :, cols] = 0
        Xf[:, :, a0 + KIND_SLICE_OLD.start + KINDS.index("silent")] = 1.0
    s2 = score(models, d, recipe, X=Xf)
    nm = d["n_moments"]
    return {"pair_order_flip_rate": float(flip), "force_music_out_mean_shift": float(np.mean(s2 - s0)),
            "force_music_out_mean_abs_shift": float(np.mean(np.abs(s2 - s0)))}


def _music_out_top(d, recipe, models, mat, remap=False):
    """Share of held-out moments where a synthetic 'music out' option (the keep option's audio cut to silence at the decision,
    described as music out / silent) out-scores every real rated option of the moment. Proxy for acceptance test 5."""
    import torch
    X = make_X(d, recipe)
    a0 = FEATS_IN[0]
    k0 = int(DEC / TICK)
    sil_h = torch.tensor([(-100 + 30) / 30] * 4 + [0.0, 1.0])
    top = n = 0
    margin = []
    for mo in sorted(mat["gate_moments"]):
        ids = mat["by"][mo]
        keep = [i for i in ids if d["fam"][i] == "keep"] or ids[:1]
        x = X[keep[0]].clone()
        m = d["mask"][keep[0]]
        nH = FEATS_IN[3]
        na = x.shape[-1] - a0 - nH - 48
        hs = a0 + na
        x[k0:, hs:hs + 6] = sil_h
        x[k0:, hs + 6:] = d["silence_ears"]
        x[:, a0:a0 + na] = 0
        if recipe == "new":
            x[:, a0 + NCH + 2 + FAMS.index("music_out")] = 1.0
            x[k0:, a0 + CHAN.index("music_out")] = 1.0
        else:
            x[:, a0 + KIND_SLICE_OLD.start + KINDS.index("rest" if remap else "silent")] = 1.0
        x = x * m[:, None]
        s_syn = score(models, d, recipe, X=x[None], M=m[None])[0]
        s_real = score(models, d, recipe, idx=ids)
        top += int(s_syn > s_real.max())
        margin.append(float(s_syn - s_real.max()))
        n += 1
    return {"moments": n, "music_out_beats_every_real_option": top / max(1, n), "mean_margin": float(np.mean(margin))}


def accept(n_ens: int = 3, copies: int = 5) -> dict:
    import torch
    from .gpu import release
    d = torch.load(ITEMS, weights_only=False)
    mat = material(d)
    exam = mat["exam"]
    parts = np.array([e["part"] for e in exam])
    cl = [e["cluster"] for e in exam]
    print(f"exam pairs {len(exam)}: {dict(collections.Counter(parts))}; train: {len(mat['moments'])} moment options, "
          f"{len(mat['mpairs'])} moment pairs, {len(mat['tpairs_all'])} transition pairs, {len(mat['absl'])} abs labels", flush=True)
    # no exam row in training (CPU check)
    exam_items = {e["a"] for e in exam} | {e["b"] for e in exam}
    for r in ("old", "new"):
        tv = train_view(mat, r)
        used = set(tv["moments"]) | {i for p in tv["tpairs"] for i in p[:2]} | {i for i, _ in tv["absl"]}
        assert not (used & exam_items), f"exam item in the {r} training set"
    bank = heard_bank()
    print(f"heard bank {len(bank[0])} windows", flush=True)
    res = {"when": time.strftime("%Y-%m-%d %H:%M"), "exam_pairs": {k: int((parts == k).sum()) for k in set(parts)},
           "dropped_gate_pairs": mat["split"]["dropped_gate_pairs"], "ensembles": n_ens, "copies": copies,
           "rule": f"not worse = lower 95% bound of paired diff >= {NOT_WORSE_MARGIN}", "per_ensemble": []}
    cors = {"old": [], "new": []}
    probes = {}
    for e in range(n_ens):
        row = {}
        for r in ("old", "new"):
            t0 = time.time()
            models = ensemble(d, mat, r, e, copies, bank=bank if r == "new" else None)
            s = score(models, d, r)
            c = pair_correct(s, exam)
            cors[r].append(c)
            row[r] = float(c.mean())
            if e == 0:
                probes[r] = {"flag": _swap(d, r, models, exam), "music_out_top": _music_out_top(d, r, models, mat)}
                if r == "old":
                    probes["old_remap"] = {"music_out_top": _music_out_top(d, r, models, mat, remap=True)}
                keep_s = s
            release(models)
            print(f"ensemble {e} {r}: {c.mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)
        res["per_ensemble"].append(row)
    cn, co = np.mean(cors["new"], 0), np.mean(cors["old"], 0)       # per-pair correctness averaged over the ensembles
    res["overall"] = boot_diff(cn, co, cl)
    res["by_part"] = {k: boot_diff(cn[parts == k], co[parts == k], [c for c, p in zip(cl, parts) if p == k]) for k in sorted(set(parts))}
    per_e = [float(a.mean() - b.mean()) for a, b in zip(cors["new"], cors["old"])]
    res["diff_per_ensemble"] = per_e
    res["probes"] = probes
    fam = d["fam"]
    tab = {}
    for f in FAMS:
        sel = np.array([fam[e["a"]] == f or fam[e["b"]] == f for e in exam])
        if sel.sum():
            tab[f] = {"pairs": int(sel.sum()), "old": float(co[sel].mean()), "new": float(cn[sel].mean())}
    res["per_family_exam_pairs"] = tab
    nw = res["overall"]["diff_95"][0] >= NOT_WORSE_MARGIN
    res["tests"] = {"not_worse_on_pairs": bool(nw),
                    "no_longer_ranks_music_out_first": bool(probes["new"]["music_out_top"]["music_out_beats_every_real_option"] <= 0.10),
                    "flag_swap_flip_rate_le_25pct": bool(probes["new"]["flag"]["pair_order_flip_rate"] <= 0.25),
                    "teacher_exam": "NOT RUN (needs the judge wired into conductor_net/rollout; not edited by this job)"}
    res["accepted_before_teacher_exam"] = bool(res["tests"]["not_worse_on_pairs"] and res["tests"]["no_longer_ranks_music_out_first"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "accept.json"), "w", encoding="utf-8"), indent=1)
    return res


def reliability(folds: int = 5, copies: int = 2) -> dict:
    """Per-family reliability r = 2 * acc - 1 from OUT-OF-FOLD predictions inside the training bucket (never the exam).
    On/off with a preset threshold (r >= 0.2 and >= 30 held-out pairs): the judge has an opinion on that family or not."""
    import torch
    d = torch.load(ITEMS, weights_only=False)
    mat = material(d)
    bank = heard_bank()
    meta = d["meta"]
    blk = lambda i: hash(("m", meta[i]["src"], int(meta[i]["t"] // 60))) if meta[i]["kind"] == "moment" else None
    sp = mat["split"]
    # fold of every training pair: moments by 60 s block, transitions by lineage group
    fo = lambda key: int(hashlib.sha1(str(key).encode()).hexdigest(), 16) % folds
    mfold = {i: fo(("m", meta[i]["src"], int(meta[i]["t"] // 60))) for i in mat["moments"]}
    tfold = {}
    tm = d["tmap"]
    for (sid, k), i in tm.items():
        tfold[i] = fo(("t", sp["group"][sid]))
    pairs = [(a, b, "m") for a, b, _ in mat["mpairs"]] + [(a, b, "t") for a, b, _, _ in mat["tpairs_all"]]
    f_of = lambda i, t: mfold[i] if t == "m" else tfold[i]
    acc = collections.defaultdict(lambda: [0.0, 0])
    from .gpu import release
    for f in range(folds):
        tv = train_view(mat, "new")
        keep = lambda i: i in mfold and mfold[i] != f or i in tfold and tfold[i] != f
        tv = {"moments": [i for i in tv["moments"] if mfold[i] != f],
              "mpairs": [p for p in tv["mpairs"] if mfold[p[0]] != f],
              "tpairs": [p for p in tv["tpairs"] if tfold[p[0]] != f],
              "absl": [(i, y) for i, y in tv["absl"] if tfold[i] != f]}
        models = [fit(d, "new", tv, seed=50 + c, bank=bank) for c in range(copies)]
        s = score(models, d, "new")
        release(models)
        for a, b, t in pairs:
            if f_of(a, t) != f:
                continue
            ok = 1.0 if s[a] > s[b] else 0.5 if s[a] == s[b] else 0.0
            for fam_ in {d["fam"][a], d["fam"][b]}:
                acc[fam_][0] += ok
                acc[fam_][1] += 1
        print(f"fold {f + 1}/{folds}", flush=True)
    out = {}
    for fam_ in FAMS:
        k, n = acc[fam_]
        r = max(0.0, 2 * k / n - 1) if n else 0.0
        out[fam_] = {"held_out_pairs": n, "accuracy": k / n if n else None, "r": r if n >= 30 else 0.0,
                     "opinion": bool(n >= 30 and r >= 0.2)}
    json.dump(out, open(os.path.join(OUT, "reliability.json"), "w", encoding="utf-8"), indent=1)
    return out


def blend_with_keep(score_move, score_keep, r):
    """The teacher's use of the judge: keep's score + r x (move's score - keep's score); r = 0 ties with keep."""
    return score_keep + r * (score_move - score_keep)


def selftest() -> dict:
    import torch
    out = {}
    # families
    assert family({"kind": "silent"}) == "music_out" and family({"kind": "rest", "option": "Fade to silence (rest)"}) == "music_out"
    assert family({"kind": "fade_in"}) == "music_back"
    assert family({"layers": [{"name": "accent hit"}]}) == "layer" and "own_hit" in _channels("accent hit")
    assert _channels("tape stop") == ["tape"] and "old_impact" in _channels("stop + slam")
    assert family({"kind": "keep"}) == "keep" and family({"steps": [{"b": "x"}]}) == "song_change"
    assert move_family("music out 16 bars") == "music_out" and move_family("accent hit") == "layer"
    assert old_judge_route({"kind": "silent"})["kind"] == "rest"
    # the remap is judge-only: the net's action tensor is never touched, with the flag on or off
    A0 = torch.tensor(np.stack([_action({"kind": k}, [10.0], "", TMAX) for k in ("silent", "rest", "keep")])).float()
    A1 = A0.clone()
    os.environ.pop("CONDUCTOR_JUDGE_REMAP", None)
    assert judge_action(A1) is A1
    os.environ["CONDUCTOR_JUDGE_REMAP"] = "1"
    try:
        B = judge_action(A1)
        i0 = len(LAYERS) + 2
        assert torch.equal(A1, A0), "judge_action changed the net's own tensor"
        assert B[0, 0, i0 + KINDS.index("rest")] == 1 and B[0, 0, i0 + KINDS.index("silent")] == 0 and torch.equal(B[2], A0[2])
    finally:
        os.environ.pop("CONDUCTOR_JUDGE_REMAP", None)
    a = action_v2({"kind": "silent"}, [10.0, 10.8], TMAX)
    assert a[:, NCH + 2 + FAMS.index("music_out")].all() and a[24, CHAN.index("music_out")] == 0 and a[26, CHAN.index("music_out")] == 1
    assert a.shape[1] == 26
    # _action untouched: same output on a fixed route (golden shape/sum)
    r = _action({"kind": "keep", "layers": [{"name": "impact", "t0": 1, "t1": 2}]}, [10.0], "", TMAX)
    assert r.shape[1] == 31 and r[:, 5].sum() > 0
    # weights
    from .guess_check import weight
    assert abs(weight(0.348, 0.086) - 0.287) < 0.01 and weight(0.9, 0.0) == 0.5 and weight(0.05, 0.1) == 0.0
    assert blend_with_keep(0.9, 0.5, 0.0) == 0.5
    # split
    sets = read_sets()
    sp = split_transitions(sets)
    gid = sp["group"]
    b = sp["bucket"]
    for g in set(gid.values()):
        assert len({b[s["id"]] for s in sets if gid[s["id"]] == g}) == 1, "a lineage group straddles buckets"
    tr_sets = {p["set"] for p in sp["train_pairs"]} | {a_["set"] for a_ in sp["abs"]}
    ex_sets = {e["set"] for e in sp["exam"]}
    assert not (tr_sets & ex_sets), "an exam set is in training"
    ex_groups = {gid[s] for s in ex_sets}
    assert not ({gid[s] for s in tr_sets} & ex_groups), "an exam group is in training"
    out["sets"] = len(sets)
    out["buckets"] = dict(collections.Counter(b.values()))
    out["exam_pairs"] = dict(collections.Counter(e["part"] for e in sp["exam"]))
    out["train_pairs"] = dict(collections.Counter(p["bucket"] for p in sp["train_pairs"]))
    out["abs_labels"] = len(sp["abs"])
    out["dropped_gate_pairs"] = sp["dropped_gate_pairs"]
    out["frozen_transition_test_sets"] = sum(1 for s in sets if s["cur"] is not None)
    D = torch.load(DATA, weights_only=False)
    out["gate_moments"] = len(gate_moments(D))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        print(json.dumps(selftest(), indent=1))
    else:
        from .gpu import job
        with job(f"judge2 {cmd}", need_mb=3000):
            print(json.dumps({"build": build_items, "accept": accept, "reliability": reliability}[cmd](), indent=1))
