# Conductor goals: the tick list

Every training result, every new net and every live change is checked against this list before anyone reports
progress. The machine checks run on a **live-path render**: a recorded mission played through the real live director
and the real player (`python -m conductor.net_director snippet <recording> [mission] [start_s] [minutes]`), never
the old shadow replay. `python -m conductor.nn.goal_check [snippet.json]` prints the ticks.

**How the ticks are measured (2026-12-19).** `python -m conductor.nn.scoreboard run <model.pt>` plays the net through the
live path on three held-out missions (missions no net trained on and the user never marked), three times each with a
different seed of the director's dice, and gives every measure below with a 95 % interval.
`python -m conductor.nn.scoreboard compare <old.pt> <new.pt>` says, measure by measure, whether two nets' intervals
separate. A tick needs the whole interval on the right side of its line: ✓ when all of it meets the line, ✗ when all of it
misses, "?" when the interval straddles the line. `python -m conductor.nn.goal_check board <board.json>` prints the ticks
of a board; `goal_check [snippet.json]` with `CONDUCTOR_CHECKS_1219=1` gives the same measures on one render.

A number on its own is not a tick. If a goal can't be measured yet, it says so and stays unticked.

## How conflicts are settled (user interview, 2026-12-19)
- **The user's marks are rough transition points** (second interview, same day; replaces "marks override everything").
  A mark says "a transition of this kind should happen about here": it rewards a move of its kind landing within ±1 bar.
  It is aspirational, not how busy the conductor is: other moves elsewhere are fine and are never penalised by a mark.
  Intensity, which part, and how it's remixed stay with the rules and the judge. A drop is a **drop in** (into intensity)
  or a **drop out** (into calm); old drop marks are sorted by what the crowd did. The marker's guesses only reward.
- **A horde (2026-12-21 user; replaces "a crowd growing or shrinking by 12+"):** worked out from the enemy counts alone, never from
  the game's own horde signal, so it carries over to other games: 20+ enemies within 20 m, up by 16+ within 6 s; the next one
  once 8 or fewer are left (the numbers live in the game's profile). The first after 45 s without a crowd is major, one mid-fight
  medium; a horde beaten (4 or fewer left for 2 s) is major after a fight of 20+ s, else minor. A smaller crowd (4 or fewer to 12+) is medium. Numbers going up and down in a
  fight are no moment. If the game plays a warning sound before a horde, it is an extra hint to build up, never relied on.
- **Moments:** When moments pile up, answer the biggest; after an answer,
  smaller moments are let go for about 8 s (a bigger one may still be answered). A change within those 8 s that the crowd
  really asks for (the part playing no longer fits, and it goes to one that does) is not a second answer (2026-12-22 user).
- **Timing:** every answer lands on the next bar line, however long the bar. "Within N s" means "by the next bar".
  A moment less than half a second before a bar line may be answered on the one after it (2026-12-22 user).
- **Remix = short.** Any of drums / bass / melody may go down as an answer, for up to 2 bars, then the whole song is back.
  A remix that short is never "calm" (G7) and never "not whole" (G1).
- **First horde after calm:** build, then drop - start the build as the horde is foreseen so the drop lands as it hits (2026-12-26: "hits" = the player and the horde meet, not the first blow the player takes).
  If it wasn't seen coming: straight to an intense part on the next bar.
- **What counts as an important kill (2026-12-21 user, approved; after three real missions with 4-8 "special killed" moments a
  minute):** a special killed within 15 m counts only when it stands out: no other special died there in the 15 s before, and
  5 or more ordinary enemies were killed since. One of several in a row does not count; a boss always does. One hit per moment, and
  no second within 8 s unless it answers a bigger one. Measured: hits a minute and the share stacked (shown under the ticks).
- **Song changes** (old G3 merged into G6): a song plays about its own length, and is left any time it has nothing
  that fits (a calm song in a horde), with a long blend or a build-drop.
- **The next song is introduced (2026-12-23 user, on an intense song going to an intense song through one bar):** an AI blend of
  4 bars or more brings the new song in, so "you know it's coming", and it lands on the new song's drop.
- **Nothing laid on top raises the volume (2026-12-23 user):** hits, inserts and the song's stingers are set against the music
  they land on (players.ACC_OVER_DB), whatever is playing.
- **A song that has just begun is not left (2026-12-23):** under a minute old, it goes on or loops while it has a part that fits;
  another song only when it has none.
- **A won mission ends high (2026-12-23 user, replaces the calm ending of 2026-12-18):** a build from boarding the Valkyrie
  (the victory cutscene), a drop as the results screen appears, and the intense part plays on until that screen closes. No
  calm part, no silence there. Learned, not a rule (nn/mission_end.py, CONDUCTOR_END_STAY).
- **A mission opens calm (2026-12-23 user):** the first part is quiet from its first second and has 25 s or more of the song
  left (net_director.opens_calm).
- **Boss:** short remixes are allowed but stay at boss intensity: hits and risers on top, drops and builds remixed in,
  parts dropped only to make those blends work. Never calm.
- **Silence (2026-12-19):** long silence is fine in a real lull (3 or fewer near for 10 s, no boss), as long as it stays
  a lull. The music comes back when enemies arrive. No music usually sits right at the start of a mission and between
  airlocks / checkpoints. All music out anywhere else, and above all with a crowd or a boss, is a miss (G7b).
- **Hub (2026-12-20, user order):** in the Mourningstar, always calm: only calm songs;
  the net picks parts itself. Live: the hub song pool is cut to calm songs (net_director `_hub_ok`, at least 50 %
  calm parts), the one rule besides cutscenes and voice ducking, until a pass is trained on the hub (training still skips it).
  Few calm songs: the same ones are played again. None calm enough: the song with the calmest parts (2026-12-23, user).
  Music out in the hub only as part of a song change (out, then the next song), the way the game does it (2026-12-20).
- **Change before the song does (2026-12-20 user + interview):** when the song's own next part won't fit (calm with a
  crowd of 8+ or a boss, intense in a real lull) judged by the crowd when that part arrives (a foreseen horde makes an
  intense part right: build, then drop), the move lands before that part: another fitting part of this song, a
  beat-matched loop of the part playing (intense parts may loop in a fight too), or another song only if this one has
  nothing that fits. Running into the misfit part and jumping away after it is a miss, worth far less than moving in time.
  Measured (no line yet): goal_check's "ran into a misfit part" line under G7; trained from pass 24 (CONDUCTOR_FB_AHEAD,
  CONDUCTOR_AHEAD_MOVES).
- **Staying at the same intensity (2026-12-21 user, "let's be incredibly clear on this"; replaces the open in-song jump limit):**
  - **Keep playing** is the default. A long intense part is fine: "we can just keep the same intensity playing without the
    need for a change, unless the song is about to change the target intensity". A same-intensity jump with nothing wrong
    coming is a miss.
  - **Loop only when needed:** the song's own next part would leave the intensity the crowd needs. The loop lands before
    that part starts, never after it, and never lands outside the target intensity. To the same part or another part of
    the same intensity.
  - **Any length, one intensity (2026-12-21 user, replaces "1-2 bars at most"):** "we should never hear a different level of
    intensity when we're trying to stay within the same level". The blend may be short or long, but everything heard on the
    way, the lead-in included, is at that intensity. The strongest thing playing counts: the end of an intense part may run a
    little into its calm part under another intense part, and a calm part's drop may lead into another calm part.
  - **Bridge it with one bar of drums (2026-12-23 user, on two quick jumps in a big fight):** "one bar where it just might be the
    drum ... hitting the toms, to bridge into a section really quickly". A needed jump between intense parts goes through one bar
    at most: the song's own drum fill, or its drums on their own, landing on the first beat of the new part. Also when the two
    parts sound alike: the tone at the two ends still differs. That bar is not a change of intensity.
  - **Sound first, then variety (2026-12-25 user, after a net played that drum bar for half of its switches):** "I would always want
    to favor a more seamless blend that sounds cooler over just straight up variety", and the net should have as many good options
    as possible. So the drum bar is one good way among many. Every landing is offered with many blends; the net picks the one that
    sounds best; having just used the same blend only settles near-ties. No quota: the scoreboard shows the mix as information.
  - **How a jump is judged:** needed = what the game's intensity asks for against what the song has coming up in the next
    couple of bars. They don't match: the jump was valid. They match: it was needless, a miss.
  - **No limit on how often**, and no "too soon after the last move", when the loop is needed - until the song is stuck:
  - **A stuck song (2026-12-22 user, after a song went round the same 29 s for over 4 minutes in a long fight):** when a fight
    outlasts the song's intense part, blend into another song at that intensity. Stuck = the music has stayed inside the same
    32 s of the song for about 64 s (twice round) with an intense part playing. Leaving then is never "cut short" (G6).
- **A blend whose landing no longer fits (2026-12-21 user, on four rendered examples):** when a fight starts while the music is
  blending to a calm part or a build (or ends while it blends to an intense one), a quick hop on the bar line takes it to a
  part that fits; the hop beat a one-bar crossfade in every example. The point has to make sense: it leaves on a whole bar
  of the blend and lands on the first beat of the new part, never a beat late; the closest long part that fits, not one far off in the song. A blend that still fits is left alone.
- **Changing the intensity (2026-12-21 user interview): fast up, long down.** Calm to intense as a fight starts: intense music
  is heard within about 2 bars (the blend itself may go on longer). In a fight a new song comes in on intense music too. Long blends are for calming down after a fight and for song changes.
- **A song with only skirmish parts when a horde hits (2026-12-21 user interview):** change to a song that has a horde part, with
  a blend. Don't loop its skirmish part.

## What it should sound like (checked on every render)

**Listening round 1 (2026-12-25 user, 12 blind clips + interview). Newer than, and wins over, G2, G7 and "Deep in a horde" where they differ:**

- **A drop-out needs a reason the player can feel.** The music going down for a bar (drums out, melody only, a breakdown put in) belongs to
  something happening to the player: grabbed, thrown, down. It starts with it and comes back exactly when it ends (landed, freed, revived).
  It may do more than that; the user's complaint is how it is done now ("not optimal"): down or back up with nothing happening is a miss.
  Down: muffled, "like you're under water", then surfacing with a drop if the horde is still there.
- **A big moment while the music is already intense enough: keep playing.** That is a right answer, not a miss.
- **Enemies near, but no real fight yet: medium music, held back; the drop comes on contact.** The number of enemies near is not enough.
- **Being hit does not set the intensity** (2026-12-26 user: "The enemy hitting you shouldn't be dictating the intensity"). A fight is the
  player and enemies being together: kills among enemies close by, or a group close by. Attacks on the player, health and toughness never count.
- **The drop lands on the clash** (2026-12-26 user: "that's the whole reason that we have this anticipation system ... so that the AI can learn
  when the most likely time is that we're going to clash with the enemies, so that we can time the drop for that"). The clash is the moment the
  player and a group really meet after a stretch without a fight. Best: a build that starts ahead and drops on it, within about half a bar.
  A few seconds late is worth less, but better than nothing. Intense well before anyone meets is wrong. No clash near: medium holds.
- **After the last enemy of a fight: calm soon,** and nothing intense comes back until something happens.
- **Promotion also needs the ear:** in blind clips of the same moments, more "what I'd expect here" than the net in the game, and no more "bad".
- The one-bar drum bridge is fine ("seamless").

| # | Goal | Machine check (goal_check.py) |
|---|------|-------------------------------|
| G1 | **The song whole between moments** (2026-12-19: a remix of up to 2 bars answering any listed moment, a horde or crowd included, is the song whole; only longer or unanswered turn-downs count) (2026-12-15 user: the constant riding of drums, bass and melody levels sounds like "filtering"; 2026-12-16 user: "we don't want the remix to destroy the song ... react to meaningful events which are sparse enough" and deep in a horde "sometimes it's not even moves it's just remix"). A short, bar-locked remix of the song's own drums, bass and melody is a wanted answer to a genuine major / medium moment; between moments the song plays as it was mixed. Calm vs intense comes from the song's own parts. **Any ducking in answer to the game starts and ends on a bar line and lasts at least one whole bar** (speech is the exception). | ≤ 1 unjustified audible move a minute (*proposed line, not yet confirmed by the user*), **and** drums, bass or melody turned down between moments (no major / medium moment in the 10 s before) ≤ 10 % of the time. A move is justified by a major / medium moment just before it, by the playing part not fitting the crowd (now or 12 s on), by the song being near its length, or by the music going out in a real lull |
| G2 | **Answers game moments by their weight** (2026-12-14 user; 2026-12-19: G2b merged in; 2026-12-21: hordes as defined above, swings of 12 no longer count, every answer by the next bar line, pile-ups answer the biggest and let smaller ones go for ~8 s). Major (first horde after a calm stretch, horde cleared back to calm, a boss): a real move - a new song, a long blend, anything - heard within 4 s. Medium (grabbed / mutant charge, thrown by a burster or ogryn, down, elites, a new kind of special, a crowd mid-fight): a short insert (the song ducks into the bar, another part of it for 1-2 bars, back) or a layer of the song's own hits / fills / risers / hooks within 2 s. Minor (a special seen, a kill burst, a crowd on its way, freed, stepping away and back): no hit or layer of its own (drums, bass and melody levels may ride), never a song change. No count limit (2026-12-15 user: "not sure we need the limit with our new tier system ... it shouldn't happen every moment but just moments big enough"): a hit / layer / insert only answers a major or medium moment. One answer per moment (2026-12-15 user: "hits way too often"; pass 17 hit the same moment again 2 s later). | ≥ 70 % of major / medium moments answered by the next bar (4 s for a first horde's build-drop), exactly once: no second answer within 8 s unless it belongs to a bigger moment (moments inside the 8 s after an answer to a bigger or equal one don't count) |
| G2b | *Merged into G2 (2026-12-19).* Replaced 2026-12-21 by the horde rule above; a boss arriving is major. | shown for reference only, not a tick |
| G3 | *Merged into G6 (2026-12-19): G3 was about song changes, which G6 covers. In-song remixing has no count goal; it comes from moments (G2).* | not a tick |
| G4 | **DJ mixing and AI blends everywhere.** Song changes and in-song moves that change the intensity use the learned blends (2026-12-21 user: loops that stay at the same intensity may use them too, of any length that keeps the intensity, or a straight bar-line join when it sounds as whole as the song itself (2026-12-23), and are not counted here) (AI blend, DJ swap, beat-mixed, Darktide-style, …). A quick fade is allowed, but only some of the time, never as the default. No 16th-note stutter, no tape-stop. | (a quick hop out of a blend whose landing no longer fits, onto a part that does, is not counted: 2026-12-21 user) ≤ 20 % of switches are plain quick fades / cuts (fade ≤ 0.5 s, no learned route) |
| G5 | **Beat-matched.** Every switch lands on the beat, both songs in phase. | ≥ 90 % of switches within 30 ms of phase |
| G6 | **Song changes when the song is due.** Near or past its length, at a lull, a part end or a surge, never cutting a song short for no reason, never overstaying it. A part of the same song that fits the moment always comes before another song; another song only if this one has nothing that fits, or is near / past its length (2026-12-14 user). A song with nothing that fits the fight or the calm may be left any time (2026-12-19). A downvoted song is left at once (owner 2026-12-19), by a blend landing within about 10 s. | no change before 80 % of the song's length unless the song has no part that fits; nothing plays > 30 s past its length |
| G7 | **The part fits the crowd** (2026-12-19; was "never calm in a crowd"). With a crowd (8+ near over 4 s) or a boss, a horde / peak part plays: skirmish parts are for skirmishes, and a song that has nothing bigger is left early (2026-12-13 user). In a real lull (3 or fewer near for 10 s, no boss) a calm part, a bridge or a build-up plays. In between, any part. Never go calm with 15+ enemies near; 12+ near is never "cleared". | Fit ≥ 85 % of the time on the held-out missions (*proposed line, not yet confirmed by the user*). Silence in a real lull counts neither for nor against |
| G7b | **Music out only in a real lull** (2026-12-19, the silence rule above). | all music out outside a real lull ≤ 2 % of the time **and** with a crowd or boss ≤ 0.5 % (*proposed lines, not yet confirmed by the user*) |
| G8 | **Boss = the whole song at full volume.** Drums, bass and melody all up, nothing turned down, for as long as the boss is alive. | drums, bass and melody all at ≥ 90 % volume (drums included, 2026-12-19) for ≥ 90 % of the time a boss is alive, not counting turn-downs of 2 bars or less that are part of a build / drop blend (2026-12-19) |
| G9 | **Seamless.** No clunky joins; a jump inside a song is fine, but it must sound as whole as the song's own changes of part (2026-12-23 user: "those jumps are fine, but they need to sound good"): never the same bar twice within a few bars, never off the beat, never like a record skipping; no two vocals at once (routes._VoxGuard on every blend path). | joins missed live = 0; vocals: by code review |
| G10 | **The user's ear.** The render was listened to and the user agreed it's getting there. | manual: ask, never assume |

## How we build it (checked on every training run)

| # | Goal | Check |
|---|------|-------|
| P1 | ONE GPU-trained net (Conductor net) ships: telemetry + now-playing + candidates → next song/section, blend type + timing, live drums / bass / melody gains. Teachers (judge, MERT, SeamNet) are training-only. | only models/conductor_net.pt is loaded live |
| P2 | Self-training is the main fuel: replay missions → net proposes → GPU renders → teachers score → net learns. Ratings seed teachers and hold out the gate. | run report |
| P3 | Promotion (2026-12-19, silence part changed 2026-12-21, moments part 2026-12-22): a net goes live only if the scoreboard says it is better - Fit **or** moments answered exactly once (G2) clearly better than the live net's (paired test on the same missions, both nets played by the same code, p < 0.01), silence outside a lull within its 2 % line (or better than the live net's with intervals that do not overlap), and no other guarded measure clearly worse by the same test - **and** the gate does not block it. The gate (held-out rated moments the net never saw) is a guard, not a measure of progress: it only blocks when the old net is clearly better. Then the user's ear (G10). | `scoreboard compare <live.pt> <new.pt>` **and** `gate_compare guard <live.pt> <new.pt>` |
| P4 | GPU, not CPU: batched torch on CUDA; no time lost to CPU loops; models released after each job. | timing breakdown in the run report |
| P5 | Portable: works on any playlist and genre; song-agnostic; tested on songs it never saw; results reported per genre. | per-playlist breakdown |
| P6 | **Sees enemies coming** (2026-12-23 user: "that should be a metric that we track"). How many new crowds it warns of 2-10 s ahead, and how many of its warnings come true, on held-out missions the foresight never learned from; every retrain reports it against the one before. | `python -m conductor.nn.foresee_check --hold` (history: cache/nn/foresee_history.jsonl) |

## Move size by situation (2026-12-16 user)
- **Larger changes get a long blend:** a song change, or going from a high-intensity situation to slow. Going up into a
  fight is fast, within about 2 bars (2026-12-21 interview, "fast up, long down").
  Exception (2026-12-19): the first horde after calm is a build, then a drop as it hits (straight to a drop if unforeseen).
- **Deep in a horde:** short moves, in-song only, and sometimes no move at all, just a remix of the playing song. Only a
  song without a horde part is changed for another one there (2026-12-21 interview).
  **2026-12-20 user (replaces "short moves" for crowd moments):** a crowd moment (a crowd, a horde mid-fight) never moves the song's position.
  Its answers: a short remix / ducking on the bar, an inserted drop (1-2 bars, then back where the song was), a layer, or
  a short blend that returns. **The song's position only moves to keep the intensity, or to change it** (2026-12-20 user):
  the part playing doesn't fit (G7), the song is about to run into a part that doesn't ("change before the song
  does"), or a major moment changes what fits (first horde, horde beaten, boss). Any other in-song jump is a miss.
  Measured (no line yet): goal_check's "in-song jumps with no intensity reason" line under G1; trained from pass 24
  (CONDUCTOR_FB_CROWD_NOJUMP).
- **Genuine events only:** things happening to the player, close by. Never things spawning off screen.
- **Mission anatomy:** lobby and walk-in are calm, building up toward the first fight. Moment-to-moment play comes first.
