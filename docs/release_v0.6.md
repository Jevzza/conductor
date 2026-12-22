## v0.6: the neural net plays everything

**Install:** download `conductor.zip`, unzip it into `<Darktide>\mods\` (you get `mods\conductor`), add `conductor` to your mod load order, start the game. See INSTALL.md, which also covers Linux.

**Updating:** replace the `mods\conductor` folder but keep `mods\conductor\data` (your playlists, processed songs and settings). Close the game and the standalone window first. Your playlist is processed once more after the first start (also if you installed the v0.6 from the morning of December 22), which is much quicker than the first time and pauses while you're in a mission.

### Requirements changed
- **You now need a graphics card with 8 GB of memory or more.** NVIDIA (GTX 16 / RTX 20 or newer) is supported. AMD on Linux (Radeon RX 7000 / 9000, through ROCm) works, tested on an RX 9070-class card. With no usable card, the net plays on the processor if it is fast enough. AMD on Windows is not supported.
- **If the card can't run the net and the processor is too slow for it, Conductor stays off** and the game's own music plays. The game chat says so once, and the reason is in `data\cache\conductor.log`. Before, those PCs got a simpler rule-based director.

### Fixed
- **First installs on Windows could stop with "Setup failed"** because one Python package couldn't be built. It now ships ready-made.

### New
- **The neural net picks all the music, in missions and in the hub.** It chooses the next song or part, how to blend into it, and how loud the drums, bass and melody are. It no longer hands over to a rule-based director anywhere.
- **Calm start:** when nothing is playing yet (you start Conductor or enter the hub), and at the start of every mission, a calm part of a random song plays until the net has seen about 10 seconds of the game.
- **Downvote:** a downvoted song is taken out of the net's choices and it picks another, with a blend. It keeps asking until the song has changed. Downvotes still last per playlist, and you can bring a song back from the options page.
- **If the net crashes,** Conductor fades out, the game's own music plays, and the net restarts by itself.
- **A newer net (2026-12-22):** the music fits the fight more of the time and jumps around far less inside a song. It leaves a part before the song turns the wrong way, and hops out of a blend that no longer fits. As a fight builds it uses more quick fades than the one before.
- **Hordes are recognised from the number of enemies around you,** not from a signal of the game.
- **No loud start.** The first song of a session fades in at the volume you last used, and the game's own music stays off while Conductor starts (for 30 seconds at most). New installs start at a Conductor volume of 80. Standalone mode remembers its volume and starts quiet the first time.
- **The hub plays calm songs only.**
- **Fewer wrong dips:** a mission giver talking across the hub no longer ducks the music. Only voices near you, and radio lines, do.
- **The AI strip:** an optional overlay at the top of the screen (switch it on with **Show the Conductor HUD**) that shows the net's moves: the songs on two decks, the blends, the crowd and what it plans next.
- **The graphics card check works for any vendor,** not only NVIDIA.
- **The net trains itself in rounds.** It replays recorded missions, proposes moves, hears them rendered on the GPU, and learns from teachers that score them. Nets are then compared on missions they never trained on. Details in docs/ARCHITECTURE.md.

### Removed
- **The old rule-based director is gone** as a player: the hub, the first seconds of a mission and PCs without a suitable card no longer use it. Its tuning tools (taste and join models, A/B tuner, critic, distillation) are gone too.
- **`"net_director": false` now means Conductor is off** (the game's music plays), not "use the old director". `"auto"` is the normal setting. `true` skips the graphics card check.
- Standalone / tabletop mode still uses the net when your card can run it, and a simple built-in director otherwise.

### Linux
Same install as before (see INSTALL.md). NVIDIA uses CUDA. AMD Radeon RX 7000 / 9000 installs the ROCm build of PyTorch on first start (tested on an RX 9070-class card; other AMD cards: a note in an issue helps).
