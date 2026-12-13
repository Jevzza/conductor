# Learning architecture (December 2026)

> **Update, v0.5:** the Conductor net (the "director network" in the plan below) is live in missions. See `conductor/nn/conductor_net.py` (the net), `conductor/nn/selftrain.py` (self-training) and `conductor/net_director.py` (the live director). The rest of this page is the plan as it was written at v0.4.

Conductor is moving from hand-tuned rules and small tree models to **GPU-trained neural networks that improve themselves**. Human ratings are no longer the fuel. They are the anchor that checks the system and keeps it honest.

The trainer ratings collected so far (around 1,150 rating records covering 3,500+ clips) are reused as they are. Every new component maps those ratings onto its own data type, so nothing has to be re-rated.

```
 recorded missions ──▶ director proposes moves ──▶ player renders them ──▶ judge scores them ──▶ train
 (telemetry, 51)        (many candidates per         (the real engine,        (JudgeNet + SeamNet)     │
                          moment)                      offline, bit-exact)                            │
        ▲                                                                                               │
        └──────────────────────── promotion gate: held-out trainer ratings ◀───────────────────────────┘
```

## Data

| Source | What it is | Used for |
|---|---|---|
| `review/ab/answers.json` (moments) | Rated options on real mission moments. Each comes with the telemetry strip, the option's action timeline, the rendered clip, a verdict and tags. | JudgeNet. Its held-out part is the promotion test. |
| `review/ab/answers.json` (quads, pairs) | Rated blends: Good, Close or Bad, plus A/B choices | SeamNet fine-tuning, and the taste model |
| `cache/game_joins/` | Darktide's own transitions, rendered from the game's Wwise rules, plus graded wrong versions | SeamNet: real "good blend" examples |
| `cache/stems/`, song analyses | 866 stem-split songs with beat and section grids | SeamNet pretraining. Every real bar line is a seamless transition, which gives millions of examples for free. |
| `recordings/*.jsonl` | Mission telemetry | The replay harness, and later self-play |
| `cache/live/sessions/` | Every input the live player received, stamped with its audio sample (from 2026-12-08) | Exact offline rebuild of what was heard in game |

In-game thumbs up/down (`cache/live/change_ratings.jsonl`) are **not** used for training. They are rated mid-fight and are too noisy.

## Components

### 1. Action log and exact rebuild: `conductor/players.py` (`ActionLog`), `conductor/reconstruct.py`

The live player logs every input it receives:

- each switch, with its final cue and whether its blend was built in time;
- layer, melody, trim, tone, scoop, loop, stinger and volume changes.

Each entry is stamped with the output sample it takes effect at. The log also stores each audio block's RMS as a fingerprint; no audio is recorded.

`reconstruct.py` runs the same player code offline on those actions and checks every block against the fingerprint. In the self-test, 1,616 of 1,616 blocks matched exactly, and the rebuild ran about 50× faster than real time.

```
python -m conductor.reconstruct rebuild [session]   # clips around every in-game switch -> review/ingame_recon/
python -m conductor.reconstruct selftest
```

### 2. SeamNet: does this audio sound like a real song or a join? (`conductor/nn/seam.py`, `seam_ft.py`)

SeamNet is a CNN followed by a transformer, working on log-mel windows of about 6 s.

**Pretraining** tells real windows from 819 songs apart from synthetic joins built on the GPU from stem spectrograms. The joins come in five kinds: cuts, same-song jumps, off-beat entries, crossfades and stem swaps.

**Fine-tuning** uses:

- the rated blends;
- the A/B choices, with a pairwise loss;
- Darktide's own transitions;
- the graded sets.

Held-out results, where 0.5 is chance:

| | v1 (synthetic only) | v2 (fine-tuned) |
|---|---|---|
| Good vs Bad blends | 0.49 | 0.61 |
| Preferred blend of a pair | 49% | 61% |
| Darktide's own transition vs a splice | 0.44 | 0.89 |

SeamNet is not live. Combining it with the deployed taste model scored **73%** on clean held-out pairs, against **77%** for the taste model alone, so it was not promoted (`conductor/nn/compare.py`).

### 3. JudgeNet: was this the right move at this moment? (`conductor/nn/decisions.py`)

Every rated trainer option is rebuilt as a decision made of three timelines on a 0.4 s grid:

- **game:** state, crowd within 20 m, arrival ETA, kills, intensity, tension, rest;
- **action:** option kind, active layer moves, song changes;
- **heard:** loudness, low/mid/high energy and flux of the rendered clip.

A small transformer predicts the verdict and 22 tags.

Results are 5-fold cross-validated, with folds split by moment so no moment appears in both training and testing:

| | JudgeNet | Baseline (option type's average) |
|---|---|---|
| Good vs Bad | 0.66 | 0.58 |
| Ranks options within a moment like the user | 0.56 | 0.58 |

Tag predictions on unseen moments are strong:

| Tag | AUC |
|---|---|
| clunky transition | 0.94 |
| clearly reacts | 0.92 |
| overdone / gimmicky | 0.86 |
| blended too quickly | 0.84 |

### 4. Automatic reward: `conductor/nn/reward.py`

Tested rule: react a lot (a big audible change from the original song) without sounding clunky, and count that as an automatic success.

On the existing ratings, these auto-success options were rated Good or Close 38–43% of the time, against a 45% base rate. **On its own, this rule is not yet a usable reward.** Verdicts also depend on energy, timing and song choice, so the reward has to model those too. See the plan below.

## Plan

1. **Judge first.** Learn the verdict from the predicted tags (clunky, late, too calm, wrong energy, reacts …) rather than directly. Add a pretrained music backbone (MERT) and an ensemble. The target is to beat the baseline on within-moment ranking, because that is the decision the live system makes.
2. **Self-play on recorded missions.** For each moment in the 51 recorded missions:
   - the director proposes many candidate moves;
   - the real player renders them offline;
   - the judge scores them;
   - the director learns from the scores.

   No human rating is needed in this loop.
3. **Promotion gate.** A new model goes live only if it beats the current one on held-out trainer moments it has never seen.
4. **Scale data without people.** Use real DJ mixes, aligned to their source tracks, as thousands of human-made blends. Use pseudo-labels from the judge ensemble on unrated renders. Use ensemble disagreement to choose the few clips worth a human ear.
5. **Director network.** It takes the game state and music state, and scores candidate moves. It replaces the hand-made picks once it passes the gate.

Heavy and long runs are scheduled after midnight and during weekday working hours, never while the machine is in active use.

## Commands

```
python -m conductor.nn.seam prep | train [steps] | eval         # SeamNet pretraining
python -m conductor.nn.seam_ft build | train [steps] | report   # SeamNet fine-tuning on ratings + game joins
python -m conductor.nn.compare                                  # SeamNet vs/with the deployed taste model
python -m conductor.nn.decisions build | cv | train             # JudgeNet
python -m conductor.nn.reward                                   # automatic reward rules vs your verdicts
python -m conductor.tune nightly 240 100 60                     # rule-parameter search (never auto-applied)
```

Trained weights (`models/`) and all data (`cache/`, `review/`, `recordings/`) are git-ignored. The release zip includes the trained Conductor net.
