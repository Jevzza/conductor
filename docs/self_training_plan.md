# Self-training plan: the Conductor net

The reference for deciding what to work on next. It records the evidence, the research it rests on, the stages,
and the acceptance test for each stage. Update the "Status" lines and the results log as stages land.

> **Status, v0.5.1:** the net is live in missions (pass 11). [ARCHITECTURE.md](ARCHITECTURE.md) describes the system as it is now. This page keeps the plan, the research and the results of the passes up to 2026-12-10.

## 1. What we are building

- ONE network ships: the **Conductor net**. It reads the game telemetry timeline, what is playing now, and candidate
  library songs/sections. It outputs which move to make, how to blend into it, and live stem gains.
- Teachers exist only during training and never ship: the **judge** (learned from trainer ratings), **MERT**, and
  **SeamNet**.
- The loop: replay recorded missions → the net proposes moves → the GPU renders them → the teachers score them →
  the net learns.
- Promotion gate: a model goes live only if it beats the current system on held-out trainer-rated material it never saw.
- Human ratings are the anchor and the gate, not the fuel. Never ask for re-rating; reuse existing ratings by
  mapping them onto new data types.

## 2. Where we are (2026-12-09)

| Measure | Value |
|---|---|
| Rated moment options | 626 options in 189 moments (`decisions.pt`) |
| Rated transitions | 254 quads + 22 pairs (`transition_test.pt`), split 50/50 into train and test halves |
| Judge, 5-fold, unseen moments: pairs ordered like the trainer | **0.564** |
| Baseline (option kind's average rating) | 0.576 |
| Judge + MERT layer 3 (`mert_check.json`) | 0.600; "wrong song" tag AUC 0.687 → 0.834 |
| Conductor net, pooled 5-fold CV gate (427 pairs) | 0.574 (judge 0.557, keep 0.532, random 0.473) |
| Conductor net, gate 2 (646 transition test pairs) | 0.59–0.62 (song-match teacher alone 0.562) |
| When to move (unseen missions) | AUC 0.91; 64% of moves land where the game calls for one (chance 15%) |
| Net agreement with teachers (unseen missions) | 47%, flat after step ~3,000, the same with 5 or 40 songs per decision |

**Diagnosis.** The net already copies its teachers about as well as it can. Adding candidates and rounds did not
move it. Its quality on held-out ratings ties the judge, because the judge is what it is imitating. The judge
itself is barely better than a lookup table. **The bottleneck is the reward model, not the policy.**

## 3. What the research says

1. **Self-training is only as good as its reward model.** Self-play (AlphaZero) works because the game supplies a
   true win signal; we do not have one. Our reward is a learned proxy.
   - Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization* (ICML 2023,
     [arXiv 2210.10760](https://arxiv.org/abs/2210.10760)): optimising a policy against a proxy reward first raises,
     then lowers the true (gold) score.
   - In their experiments the gold score attainable rises smoothly with reward-model size.
   - Lesson: improve the reward model first, and stop policy optimisation at the best held-out gate score, not at
     the best proxy score.
2. **Grow the reward model from few labels (SURF).** Park et al., *SURF: Semi-supervised Reward Learning with Data
   Augmentation* (ICLR 2022, [arXiv 2203.10050](https://arxiv.org/abs/2203.10050)) cuts the human feedback
   preference-based RL needs with two tools:
   - (a) pseudo-label unlabeled pairs with the current reward model, but only where it is confident;
   - (b) temporal cropping: train on random sub-windows of each segment.
   - This fits exactly: we have few ratings and millions of unlabeled rendered candidates.
3. **Iterate teacher → student (Noisy Student).** Xie et al., *Self-training with Noisy Student* (CVPR 2020,
   [arXiv 1911.04252](https://arxiv.org/abs/1911.04252)):
   - Train the student on labeled + pseudo-labeled data with noise (augmentation, dropout, stochastic depth) while
     the teacher labels without noise.
   - Make the student equal or larger than the teacher.
   - Then the student becomes the next teacher. Repeat.
4. **Free supervision from real music (no humans).**
   - Neural Loop Combiner (Chen et al., ISMIR 2020, [arXiv 2008.02011](https://arxiv.org/abs/2008.02011)) learns
     musical compatibility from real loop combinations as positives and mined negatives (shuffled, shifted). Its
     models beat the rule-based approach in a user study.
   - DJtransGAN (Chen et al., ICASSP 2022, [arXiv 2110.06525](https://arxiv.org/abs/2110.06525)) learns DJ
     transitions from real-world DJ mixes without paired labels.
   - Our equivalents:
     - how producers raise and lower stems in the songs themselves (positives) vs shifted or shuffled stems
       (negatives);
     - Darktide's own designer-written interactive-score rules (375 transitions, decoded) as positives for
       "which music fits which game state";
     - DJ mixes (mostly electronic; we would need the mix audio).
5. **No established recipe for our exact problem.** A 2025 review of experience-driven game adaptation
   ([arXiv 2505.01351](https://arxiv.org/abs/2505.01351)) finds telemetry the most common sensing input and calls
   closing the player-experience loop an open challenge. We found no published RL or self-training system for
   music selection from game telemetry, so we test every step against our own gates.

## 4. The plan

Order matters: R before P. Each stage has one acceptance test; if it fails, we do not build on it.

### R: reward model (the judge), first

One benchmark for every judge change, the **judge bench**:
- 5-fold CV by moment on the rated moment options (pairs ordered like the trainer, #1 pick rating);
- plus the transition test half (646 pairs).

Fixed folds, fixed seeds, results appended to `cache/nn/judge_bench.jsonl`.

- **R0. Bench harness.** One command produces the numbers above for any judge variant:
  `python -m conductor.nn.judge_bench base|trans <w>`. *Status: done 2026-12-09.*
- **R1. Use all existing ratings in one judge.** Today the judge trains only on moment options. The quads and pairs
  (the transition ratings) become extra training pairs, through the same timeline encoding that
  `transition_test.py` already builds. Only the training half is used; the test half stays a gate.
  *Accept:* judge bench moment pairs ≥ R0, and transition test pairs > the song-match teacher (0.562).
  *Status: passed 2026-12-09 at weight 0.5* (moments 0.564 → 0.569, transitions 0.542 → 0.605). The training half
  reaches 0.98, so the judge memorises it: R4 augmentation should target this.
- **R2. MERT ears, consistent between training and self-play.**
  - The judge must hear rated clips and rendered candidates the same way.
  - Plan: a small **MERT student** predicts MERT's description (PCA of layers 3/6) from the renderer's spectrogram.
  - It is trained self-supervised on all library songs (unlimited data, no labels).
  - The judge then gets the student's features for both rated clips and candidates.
  - *Accept:* student reproduces MERT PCA features with R² ≥ 0.7 on held-out songs, and the judge bench rises to
    at least the measured +MERT level (0.60 pairs).
  - *Status: passed 2026-12-09.* Student R² 0.725 on held-out songs, but 0.616 on rated clips' real audio: a gap
    between renderer spectrograms and real audio, to close later (e.g. train on real mixes too). Judge bench:
    moments 0.597, #1 pick 0.681, AUC 0.716, transitions 0.644.
- **R3. Ensemble + uncertainty.** 5 judges with different seeds and data order. The spread of their scores is the
  confidence used by R4 and by the policy (penalise moves where the teachers disagree).
  *Accept:* high-agreement predictions are measurably more accurate on held-out pairs than low-agreement ones.
  *Status: passed 2026-12-09* (5 seeds). Bench: moments 0.623, #1 pick 0.730, AUC 0.727, transitions 0.642.
  When all 5 agree: transitions 0.80 right vs 0.59 when split (strong); moments 0.64 vs 0.61 (weak). So
  pseudo-labels from agreement alone are only ~64 % right on moment-type pairs: R4 must also require a margin.
- **R4. SURF: pseudo-labels + temporal cropping.**
  - Score pairs of rendered candidates for the same moment.
  - Keep a pair as a pseudo-label only where the ensemble is confident (all agree, margin above a threshold
    chosen on held-out data), and retrain.
  - Add random temporal crops of each 38 s window as augmentation.
  - *Accept:* judge bench up on held-out ratings vs R3. If it goes down, lower the pseudo-label weight or raise
    the threshold.
- **R5. Free-positive teachers (no humans).** Each is a contrastive model: real = positive, mined = negative.
  - **Stem dynamics:** how drums/bass/top really move inside each song vs time-shifted or shuffled versions. This
    is the teacher for the live remix (the target feel: stems rising and falling with the crowd).
  - **Game-state fit:** Darktide's decoded score rules, i.e. which cue the game plays in which state.
  - **Song-to-song fit:** extend the tempo/key/timbre song-match teacher with MERT, trained on the transition
    ratings' training half plus mined negatives.
  - *Accept, per teacher:* it beats chance clearly on its own held-out mined pairs, AND adding it to the reward
    does not lower the judge bench.

### P: policy (the Conductor net), after R improves

- **P1. Distil against the improved reward.** Same rounds pipeline: fresh songs per round, polite mode. Reward
  = judge ensemble mean − λ·ensemble spread + R5 teachers.
- **P2. Noisy Student iterations.**
  - The net trains with noise (made-up variants, temporal crops, dropout).
  - Each generation's net, if it passes the gate, helps label the next generation's candidates.
  - Keep the student the same size or larger.
- **P3. Stop rule.** Keep the checkpoint with the best held-out gate, never the best teacher-agreement (the
  overoptimisation lesson). The gate is the pooled 5-fold CV plus the transition test half.

### M: musical structure of the net's moves (2026-12-09, from the first shadow replay)

The first shadow replay showed the net changing songs every ~15 s. 250 of its 260 moves were song changes, all of
them crude cuts or crossfades. The user's rule:

- **React inside the current song.** Jump between its sections and remix its stems.
- **Change songs only after a couple of minutes, in a lull, or when the game suddenly surges** (a horde or boss
  kicks off). This is how the old state director behaved.
- **Song changes use the real transition work:** builds, breakdowns, bridges, swaps and DJ mixes (`routes.py`,
  `LEAD_STYLES`), not six crude joins.

Steps:

- **M1. Within-song jumps + song-change gate (done 2026-12-09).**
  - Each decision offers 6 sections of the current song, each as a cut or a 2 s blend.
  - `may_change()` allows a song change only when:
    - the song has played ≥ 120 s and the last 8 s are at or below calm-ish level 1; or
    - it is a surge (+1.5 level in the last 4 s); or
    - the song is running out.
  - The gate is applied to the training targets and to the shadow replay.
  - Gate frequency on the existing moments: surge 1.4 %, lull 29 %.
- **M2. Real transitions as the net's song-change candidates.**
  - Generate song changes with the existing route generator (`routes.candidates` / `natural_routes`), including
    bridging through the target's build or the current song's breakdown.
  - Port each route style to the GPU renderer as segments + stem-gain lanes:
    - swap, dj, mix, tease, strip, layer, hook and riser map directly;
    - filter, echo and reverb need GPU effects.
  - Validate each ported style against the CPU `routes.render` the way `gpu_render.validate` does.
  - **Status (2026-12-09): built.**
    - `nn/gpu_routes.py` has a song-structure table: 818 songs, 521 with builds into a section, 156 with
      cached hooks.
    - Each decision offers 8 joins per candidate song, named as the live log names them:
      - 1-bar blend, 2-bar blend, echo out, Darktide-style, punch in;
      - beat-mixed with bass swap, and DJ swap (dj, djverb or djblend), both entered through the new song's
        build into its drop;
      - an AI blend: the live director's recipes or a generated plan (`ab._gen_sample`), with hooks.
    - That gives 73 candidates per decision: keep, 20 stem remixes, 12 same-song jumps and 5 songs × 8 joins.
    - Both GPU renderers gained mel-band / FFT frequency splits, equal-power fades and the routes
      `_hold_level` make-up gain.
  - **Validation** (`gpu_routes validate`, GPU vs CPU `routes.render_audio`, per-tick loudness / low / mid / high):
    - The floor is a plain cut: corr 0.81 / 0.91 / 0.77 / 0.88 and 2.65 dB. It comes from mono, mel
      resolution and no rubberband.
    - At or near the floor (2.4–3.9 dB):
      - all direct styles;
      - mix, dj, djverb, djblend;
      - the recipes;
      - the live AI blends.
    - **Swap styles were 5–6 dB off** (they depend on `_adapt_plan`'s gap rebuild). They were dropped from
      the pool because the live director never picks them.
- **M3. Shadow renders through the live player.** The net's choices are played by the real `LocalPlayer` (the
  `reconstruct.py` path), so B sounds like live (stem remix, ducking, presence) and A is bit-exact.
- **M4. Retrain the net on M1 + M2 (after midnight), then shadow again.** Acceptance:
  - the net's song changes come at lulls or surges, using real transitions;
  - most of its moves are within-song.

### S: live stem remix (the target feel)

- Once R5 stem dynamics exists, the net's stem-gain output is trained against it plus the crowd/telemetry fit.
- It is scored on the rated "stems follow the crowd" options.

## 5. Decision rules

- **Judge bench flat after R1–R4:** the ratings are the limit. Lean on R5 (free positives) rather than more
  policy work.
- **Gate falls while teacher agreement rises:** overoptimisation. Stop earlier and add the uncertainty penalty.
- **A change helps teacher agreement but not the gate:** do not ship it.
- **Never** train on in-game thumbs, never ask for re-rating, never run the long jobs while the game is being played.

## 6. Operating rules

- All training is batched torch on CUDA, with data kept on the GPU. Release VRAM between phases (`nn/gpu.py`).
- **Polite mode** (automatic when a Parsec client is running):
  - memory cap leaving 6 GB free;
  - small render batches and a 120-song cache;
  - idle gaps between GPU bursts.
- Polite mode runs at about a quarter of full speed. Use rounds (fresh songs each round) rather than one large
  candidate store.
- `python -m conductor.nn.conductor_net run all <songs> <steps> <copies> <every_s> <fold|-> <rounds> <polite|full|auto>`

## 7. Results log

| Date | Stage | Result |
|---|---|---|
| 2026-12-09 | baseline | net 5-song: CV pairs 0.574, gate 2 0.59–0.62; judge CV 0.564 |
| 2026-12-09 | rounds | 8 rounds × 5 songs (all 818 songs seen): unseen loss/agreement flat through round 7 (2.15 / ~47%, same as the 5-song run); crashed rendering round 8 (wall-clock pacing bug, fixed). Not rerun: policy work waits on R |
| 2026-12-09 | R0 | judge bench: moments pairs 0.564, #1 pick 0.645, transitions test half 0.542 |
| 2026-12-09 | R1 | + transition pairs: w 0.5 → moments 0.569, transitions 0.605 (w 1: 0.557/0.611; w 2: 0.541/0.604); chosen w = 0.5 |
| 2026-12-09 | R2 | MERT student (`mert_student.py`): R² 0.725 held-out songs / 0.616 real clips. Judge R1+student: moments 0.597, #1 pick 0.681, AUC 0.716, transitions 0.644 (all up) |
| 2026-12-09 | R3 | 5-seed ensemble: moments 0.623, #1 pick 0.730, AUC 0.727, transitions 0.642; all-agree accuracy 0.80 (transitions) / 0.64 (moments) |
| 2026-12-10 | night pass 1 | M2 live joins + jump points, 4 rounds: gate (moments, transitions) .605/.570, .513/.591, .580/.574, .555/.590 - no gain after round 1. Shadow: 4.6 song changes/10 min, 28/46 forced (song ran out), loudness~game corr .03, surge -0.2 dB |
| 2026-12-10 | R4 | SURF (pseudo-pairs ~9k/fold, margin 1.0, w 0.5, crops): moments .621, AUC .735, transitions .630 vs R3 .623/.727/.642 - no win, not wired |
| 2026-12-10 | night pass 2 | + runway (loop-back jumps offered/rewarded near song end, w_run 2) + w_level 2, 4 rounds: .538/.567, **.605/.602**, .538/.593, .580/.618. Round 2 shipped (gate mean .604 vs .588). Shadow: in-song .88 (was .74), 4.0 changes/10 min, forced 14/40, seams .76 natural (played .67), surge +3.1 dB (played +0.8), loudness~game corr -.03 (played .13) |
| 2026-12-10 | fixes | render_batch padded every chunk to the batch's longest plan -> VRAM spill stalls; now per-chunk sizing (identical output). run() frees last round's candidate store before the next |
| 2026-12-10 | loop rewards (code) | no hard same-part rule (learned instead); free jumps (any downbeat -> any downbeat, scored by SeamNet) fill empty jump slots (empty .70 -> .005); w_loop: reward same-part loops while the game holds its band at a part end, the song's own build-up/bridge on band shifts (by direction), and penalise non-crossfade song changes at dips. Not trained yet |
| 2026-12-10 | pass 3 | + w_loop 1.5, free jumps, live-polite (2 rounds): gate .580/.565, .546/.577 - below pass 2 (.604), not promoted. Shadow: in-song .94, 2.3 changes/10 min (median 117 s, forced 8/23), seams .82 natural, loudness corr .08 (played .10), surge -0.45 dB. 240 of 279 jumps were free jumps |
| 2026-12-10 | crowd level | intensity everywhere (teacher level, lull, surge, loop band, loudness reward, shadow) = the clip-review crowd level (`selftrain.crowd_curve`: foe_20 vs rolling 15 s peak, eased; full crowd 3, boss 4) instead of the game's state label (flat "horde" for minutes). Sample of 3,000 moments: surges 4.7 % (was 2.7 %), drops 8.4 %, lulls 40 %. Needs retraining |
| 2026-12-10 | song-length budget + stem head (code) | a song plays about its own length: change allowed once it has played its length -15 s at a lull / part end / surge, any time 15 s past it (lull-after-2-min rule removed; surges still after 2 min). Net input `due` (song time vs length); w_due rewards crossfading out when due and penalises staying when overdue; loops/loop-backs not rewarded when due. Stem head: 3 gains (drums/bass/top) per decision, teacher = set 5A crowd rule vs the playing part's heat (top .15-1, drums .55-1, bass .75-1); shadow rides them. Real moments: 53 % already past their song's length (the old director looped ~5 min). Smoke test OK. Pass 4 scheduled 00:05, promotion only if gate > pass 2 .604 |
| 2026-12-10 | judge ears wired (R2/R3 into self-play) | self-training's judge never had the MERT student (benched .623 moments, used .569). Now: judge trains with the student's 48 dims on rated clips; in self-play the student runs on every rendered move (calibrated render -> real: test R² .33 -> .53) and the judge scores each render batch at once (no 11 GB feature store). `teacher_check ears`: judge verdict real vs rendered ears rank corr .81. Smoke (1 recording): judge alone on gate moments .513 (was .454); render +30 %/round. `CONDUCTOR_JUDGE_EARS=off` falls back |
| 2026-12-10 | paired gate | `gate_compare A B`: both nets on the same held-out pairs, bootstrap over moments / transition sets. Reproduces the gate exactly. Pass 2 vs pass 1: disagree on 197 pairs, pass 2 right on 109; chance really better .71 (gate mean) / .91 (pooled). Promotion now = pooled chance >= .90 vs the live net |
| 2026-12-10 | teacher check | `teacher_check all` before each pass: ears render-vs-real + judge 5-fold; self-training uses the eared judge only if ears rank corr >= .7 and the judge beats R0 on both tests. Reward rules can't be scored on ratings (rated clips lack mission state): checked after a pass by shadow_check |
| 2026-12-10 | M3 live net (code) | `conductor/net_director.py`: opt-in (`config.json` "net_director": true / CONDUCTOR_NET=1). In missions the net decides every 2 s exactly as the shadow replay (past-only game strip from live telemetry, candidates from the PLAYING playlist only, GPU render, move-now vs theta, 8 s cooldown) and its moves become the live player's Cues: jump points / own builds = seam jumps, song changes = the live join styles via cue.route (lead styles switch on the bar and play B's build to its drop), stem remixes + the stem head = melody / layer levels (app micro-lulls off while the net is in charge). StateDirector runs underneath (its state is a net input; hub, mission start and any 3 errors are its). Offline test (`python -m conductor.net_director test <rec>`): 0 errors, ~0.14 s/decision, 2.1 GB VRAM, all 24 join candidates -> valid Cues |
