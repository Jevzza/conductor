# Conductor goals: the tick list

Every training result, every new net and every live change is checked against this list before anyone reports
progress. The machine checks run on a **live-path render**: a recorded mission played through the real live director
and the real player (`python -m conductor.net_director snippet <recording> [mission] [start_s] [minutes]`), never
the old shadow replay. `python -m conductor.nn.goal_check [snippet.json]` prints the ticks.

A number on its own is not a tick. If a goal can't be measured yet, it says so and stays unticked.

## What it should sound like (checked on every render)

| # | Goal | Machine check (goal_check.py) |
|---|------|-------------------------------|
| G1 | **Stems follow the crowd, musically.** The melody rides the crowd gently, with momentum: changes ease in and out (up over ~2.5 s, down over ~4 s), never twitchy, and the stem ride alone never takes the melody below 0.6. A horde that hits all at once slams in at once. Big drop-outs and slam-ins come from bar-locked DJ moves, in-song jumps and remixes, not from turning the volume. Intensity = crowd level (foe_20 vs its 15 s peak), never the game's state label (boss is the one exception). (Was 2026-12-10 'set 5A: drop to drums + bass when the crowd thins' - 2026-12-11 user: over a whole mission it sounds like someone turning the volume up and down.) | top-stem level vs crowd level corr ≥ 0.3, **and** top < 0.6 for ≤ 15 % of the time, **and** ≤ 6 stem-ride changes per minute |
| G2 | **Reacts to every change, fast.** Crowd clears or surges, elites arrive, 8+ kills at once (a burster goes off): the music answers on the next half-beat with a move (stem ride, blend to a big moment of the song, or a new song). | ≥ 70 % of game events get an audible answer within 2 s (a surge/clear counts from where the crowd starts to change; a kill burst from the burst) |
| G3 | **Moves a lot.** Leaning towards more reaction, never "too twitchy": at least one audible move per ~37 s. | moves per minute ≥ 1.6 |
| G4 | **DJ mixing and AI blends everywhere.** Jumps to another part of the same song, loops, and song changes all use the learned blends (AI blend, DJ swap, beat-mixed, Darktide-style, …). A quick fade is allowed, but only some of the time, never as the default. No 16th-note stutter, no tape-stop. | ≤ 20 % of switches are plain quick fades / cuts (fade ≤ 0.5 s, no learned route) |
| G5 | **Beat-matched.** Every switch lands on the beat, both songs in phase. | ≥ 90 % of switches within 30 ms of phase |
| G6 | **Song changes when the song is due.** Near or past its length, at a lull, a part end or a surge, never cutting a song short for no reason, never overstaying it. | no change before 80 % of the song's length without a game event; nothing plays > 30 s past its length |
| G7 | **Never calm in a crowd.** Never go calm with 15+ enemies near; 12+ near is never "cleared". | top level < 0.5 with 15+ near for ≤ 5 % of that time |
| G8 | **Boss = the most intense music.** | during a boss, stems ≥ 0.9 |
| G9 | **Seamless.** No clunky joins; no two vocals at once (routes._VoxGuard on every blend path). | joins missed live = 0; vocals: by code review |
| G10 | **The user's ear.** The render was listened to and the user agreed it's getting there. | manual: ask, never assume |

## How we build it (checked on every training run)

| # | Goal | Check |
|---|------|-------|
| P1 | ONE GPU-trained net (Conductor net) ships: telemetry + now-playing + candidates → next song/section, blend type + timing, live stem gains. Teachers (judge, MERT, SeamNet) are training-only. | only models/conductor_net.pt is loaded live |
| P2 | Self-training is the main fuel: replay missions → net proposes → GPU renders → teachers score → net learns. Ratings seed teachers and hold out the gate. | run report |
| P3 | Promotion gate: it goes live only if it beats the current net on held-out rated moments it never saw. | gate_compare pooled chance ≥ 0.9 **and** G1–G9 no worse on the live-path render |
| P4 | GPU, not CPU: batched torch on CUDA; no time lost to CPU loops; models released after each job. | timing breakdown in the run report |
| P5 | Portable: works on any playlist and genre; song-agnostic; tested on songs it never saw; results reported per genre. | per-playlist breakdown |
