"""Review page data for the song event map (2026-12-11): the labelled review songs -> review/song_events/
(data.json + audio/<key>.mp3, 96 kbps). The page itself is review/song_events/index.html.

  python -m conductor.nn.song_events_site
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from .seam import HERE
from .song_events import REVIEW, STEMS_DIR

OUT = os.path.join(HERE, "review", "song_events")


def build():
    R = json.load(open(REVIEW, encoding="utf-8"))
    os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
    songs = []
    for k, r in R.items():
        co = json.load(open(os.path.join(STEMS_DIR, k + "_callouts.json"), encoding="utf-8"))
        src, title = co["path"], co["title"]
        genre = os.path.basename(os.path.dirname(src))
        mp3 = os.path.join(OUT, "audio", k + ".mp3")
        if not os.path.exists(mp3):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-ac", "2", "-b:a", "96k", mp3], check=True)
        n = len(r["bars"])
        songs.append({"key": k, "title": title, "genre": genre, "audio": f"audio/{k}.mp3",
                      "bars": [b[0] for b in r["bars"]] + [r["bars"][-1][1]],
                      "drums": r["on"]["drums"], "bass": r["on"]["bass"], "other": r["on"]["other"],
                      "level": r["level"],
                      "sections": [{"t0": round(s[0], 2), "t1": round(s[1], 2), "label": s[2], "bars": s[3]} for s in r["sections"]],
                      "hooks": [{"t0": round(h[0], 2), "t1": round(h[1], 2), "motif": h[2], "occ": h[3], "of": h[4],
                                 "loops": h[5]} for h in r["hooks"]],
                      "spans": [{"t0": a, "t1": b, "type": c, "detail": d} for a, b, c, d in r["spans"]],
                      "desc": r["desc"],
                      "events": [{"t": round(e[0], 2), "type": e[1], "detail": e[2]} for e in r["events"]],
                      "moves": [dict(m, t=round(m["t"], 2)) for m in r["moves"]], "n_bars": n})
    order = ["Darktide OST", "Darktide", "Darktide II", "DNB", "Video Games"]
    songs.sort(key=lambda s: (order.index(s["genre"]) if s["genre"] in order else 9, s["title"]))
    json.dump({"songs": songs}, open(os.path.join(OUT, "data.json"), "w", encoding="utf-8"))
    return songs


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for s in build():
        print(s["genre"], "|", s["title"], "|", len(s["sections"]), "sections,", len(s["events"]), "events,",
              len(s["moves"]), "moves")
