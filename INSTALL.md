# Conductor: install and use

Conductor plays your own music in Warhammer 40,000: Darktide and steers it with the game. It stays calm while you explore and builds into fights, hordes and bosses, joining songs the way a DJ would.

It comes in two forms, from the same folder:

- **In-game mod**: follows Darktide automatically.
- **Standalone**: no game needed. A web page with Calm / Tension / Fight / Horde / Boss buttons, for tabletop sessions (D&D and the like).

---

## What you need

- Windows 10 or 11, 64-bit.
- **A graphics card with 8 GB of memory or more:** NVIDIA (GeForce GTX 16 series, RTX 20 series or newer), or AMD on Linux (Radeon RX 7000 / 9000; tested on an RX 9070-class card). Conductor's neural net chooses all the music and needs it. See [The neural net](#the-neural-net).
  - **No such card:** Conductor stays off and the game's own music plays. It tells you once in the game chat.
  - **AMD on Windows:** not supported.
- About 7 GB of free disk space, plus about 10 MB per song.
- An internet connection for the first start and for adding playlists.
- **In-game only:** the Darktide Mod Framework (DMF) and the Darktide Mod Loader, the same as any other Darktide mod.

---

## Install

1. Unzip `conductor.zip`. You get a folder called `conductor`.
2. Move that folder into `<your Darktide folder>\mods\`. You should end up with `...\Warhammer 40,000 DARKTIDE\mods\conductor\conductor.mod`.
3. **In-game only:** open `mods\mod_load_order.txt` and add the line `conductor` (anywhere after `dmf`).

That's the whole install. Everything Conductor uses (Python, models, ffmpeg, downloads, your settings) stays inside `mods\conductor`, and nothing is installed anywhere else.

### First start (one time)

The first time Conductor starts, in game or standalone, it downloads its Python packages. That's about 3.5 GB, mostly PyTorch for your graphics card, and can take 10 to 30 minutes depending on your connection.

- **In game:** a progress bar appears near the top of the screen in the hub or a mission. In the main menu, just give it a few minutes.
- **Standalone:** the black console window shows the progress. Leave it open.

After that, it starts in seconds.

---

## Adding music

Conductor plays from **playlists**. A playlist can come from any of three sources:

| Source | How |
|---|---|
| **Spotify** | Paste a playlist link. Conductor downloads the songs. |
| **YouTube Music / YouTube** | Paste a playlist link. Conductor downloads the songs. |
| **Your own files** | Make a new folder inside `mods\conductor\data\playlists\`, for example `data\playlists\My Battle Mix\`, and copy your songs into it (mp3, m4a, flac, ogg, opus or wav). |

**What makes a good playlist:** a mix of intensities. Conductor matches the music to what's happening, so it needs something to pick from at every level:

- **A few calm songs,** or songs with long quiet stretches, for the hub and for exploring.
- **Plenty of songs with build-ups and drops,** for ordinary fights. These are the most useful, because one song covers calm, build and fight.
- **Some songs that stay intense,** for hordes and bosses.

You don't need many calm songs, because Conductor can loop the calm parts. More songs means less repetition.

Every new song gets **processed** once: Conductor finds its beats, sections and instruments. This is the slow part. Expect it to take a while for a big playlist, even with a fast graphics card. A progress bar shows how far along it is, and Conductor switches to the playlist by itself when it's done. Adding the same link again later only fetches the new songs.

The drums, bass and melody are separated by a splitter that needs the graphics card (about 2 GB of its free memory). It's downloaded with the first songs you add (700 MB). Where it can't run, a simpler splitter does the job.

The last step, "getting the neural net ready", gets what the neural net needs to know about your songs. It needs the graphics card.

A folder of your own files shows up in the playlist list marked **"not processed - pick to process"**. Pick it and processing starts.

---

## Using it in game

Open **Options → Mods → Conductor**. The main settings:

- **Add playlist (Spotify link)** / **Add playlist (YouTube Music link)**: paste a link and press Enter.
- **Redo older songs with the better splitter** (off by default): redoes the songs you processed before v0.7, roughly half a minute each, longer on older cards. It runs in the menus and the Mourningstar, stops during missions and carries on afterwards. You hear the redone songs from the next game start.
- **Playlist**: which playlist to play. New playlists appear here after a game restart.
- **Next playlist** (key): switch playlists on the fly.
- **Replace game music**: silences Darktide's own score while Conductor plays. Your in-game Music volume slider then controls Conductor.
- **Conductor level**: make your music louder or quieter relative to the game.
- **Gameplay music direction**: leave it on *Conductor*. *Native game* reads the game's own music states more literally.
- **Downvote current song** (key, unbound until you bind it): never plays this song again in this playlist. The net takes the song out of its choices and changes to another song now, with a blend. Chat says so. Downvoted songs are listed at the bottom of the options page, per playlist, with an X to bring a song back.
- **Show the Conductor HUD** (checkbox, off by default) and **Toggle the Conductor HUD** (key): everything Conductor draws on screen, including the AI strip, an overlay at the top of the screen that shows the net's moves. Chat messages are not part of it.

The music app starts with the game and closes when the game closes.

### The neural net

Conductor's neural net chooses all the music, in missions and in the hub: the songs, the blends, and how loud the drums, bass and melody are as the fight goes on. It uses about 2 GB of the card's memory while the game runs.

- **What plays when:**
  - The first seconds after you start Conductor, enter the hub or start a mission, a calm part of a random song plays. The net takes over after about 10 seconds, once it has seen some of the game.
  - **Downvote** takes the song out of the net's choices, and it picks another.
  - If the net crashes, Conductor fades out and the game's own music plays while the net restarts.
  - During cutscenes the game's own music plays.
- **Which PCs:** it switches itself on when your graphics card can run it (8 GB or more; NVIDIA GTX 16 / RTX 20 or newer, or AMD on Linux). On any other PC Conductor stays off and the game's music plays.
- To see which it is, look for the line `Conductor net: on` or `Conductor is off ...` in `mods\conductor\data\cache\conductor.log`.
- **The `net_director` setting** in `mods\conductor\data\config.json`: `"auto"` is the normal setting. `false` switches Conductor off, for example because you need the graphics memory (close the game first). `true` skips the graphics card check. It no longer switches back to a simpler director: there isn't one.
- The net only knows songs that went through processing. If you update from an older version, your playlist is processed once more after the next start. That's much quicker than the first time, and it pauses while you're in a mission.

---

## Using it standalone (tabletop / D&D)

1. Double-click **`Conductor Standalone.cmd`** in `mods\conductor\`. You don't need to start the game.
2. A page opens in your browser at **http://127.0.0.1:8770** once Conductor is running. The very first start installs its packages before that.
3. No music yet? Paste a Spotify or YouTube Music playlist link into the **Add a playlist** box on the page and press **Add**. To use your own files instead, put them in a folder in `data\playlists\` (see above) and pick that folder in the dropdown. A progress bar shows the processing, and the playlist opens by itself when it's ready.
4. Press a state button when the scene calls for it:
   - **Calm**: exploring, talking, the tavern.
   - **Tension**: something's wrong, a build-up.
   - **Fight**: combat.
   - **Horde**: everything is on fire.
   - **Boss**: the big one.

**How the page behaves:**

- Music changes on the next musical beat or phrase, not mid-bar. The card under the buttons shows what's coming: from what to what, what kind of blend, and a countdown with a timeline of each layer (drums, bass, melody) fading in and out.
- **Pause** fades the music out, and **Play** fades it back in where it left off.
- **Next song** picks another song for the same state.
- The neural net picks the music here too, if your graphics card can run it (the same rule as in the game). Otherwise a simpler built-in director does.
- Volume and the playlist dropdown are at the bottom.

**Control it from your phone or tablet:** start it with `--lan`. Either run `"Conductor Standalone.cmd" --lan` from a command prompt in that folder, or edit the last line of the .cmd file. The console window then shows the address to open on the phone, on the same Wi-Fi (`http://<this PC's IP address>:8770`). Windows may ask to allow it through the firewall.

Close the console window to stop. Starting it a second time just opens the page again. Add `--no-browser` if you don't want the page to open by itself.

You can use standalone and the game on the same install. They share playlists and processed songs.

---

## Updating

Replace the `mods\conductor` folder with the new one, but **keep `mods\conductor\data`**. That folder holds your playlists, processed songs, settings and learned preferences. Everything else can be overwritten. Close the game and the standalone window first.

If you deleted the old folder instead of copying over it, the next start downloads the Python packages again. The neural net and the game profile (`data\profiles\darktide.json`) always come from the version you installed.

Updating from v0.5 or older: the old rule-based music director is gone from the game, and so is its `"net_director": false` meaning (see above). Your downvotes, playlists and processed songs carry over.

## Uninstalling

Delete `mods\conductor` and remove `conductor` from `mod_load_order.txt`.

---

## Troubleshooting

| Problem | Look at |
|---|---|
| First start / app won't start | `mods\conductor\data\boot.log` |
| Music app errors | `mods\conductor\data\cache\conductor.log` |
| A playlist didn't download or process | `mods\conductor\data\cache\addlist.log` |

- **No music in game:** check that `conductor` is in `mod_load_order.txt`, that **Start Conductor with the game** is on, and that a playlist with processed songs is selected.
- **Spotify download fails for some songs:** spotDL finds each song on YouTube, and a few may not match. Those songs are skipped and the rest still work.
- **"A playlist was interrupted":** the PC or Conductor was stopped while a playlist was being processed. Add or pick it again and it carries on where it was.
- **Conductor is off and the game's music plays:** the card is too small (under 8 GB), too old, or PyTorch can't see it. The reason is in `conductor.log` and shown once in the chat.
- **Processing is very slow:** without a supported graphics card it runs on the CPU, which takes several minutes per song.
- **Standalone page won't open:** make sure the console window is still open and nothing else is using port 8770. To use another port, start it with `--port 8771`.

### Linux (Steam + Proton)

The in-game mod works on Linux. The music app runs natively with a Steam launch option. See `README.txt` in this folder for the steps. NVIDIA cards use CUDA. AMD Radeon RX 7000 / 9000 cards use the ROCm build of PyTorch, which Conductor installs on first start (tested on an RX 9070-class card). Other AMD cards: a note in an issue helps. If you already have launch options, keep them first and put Conductor's part **at the end**: `<your options> "<path>/launch.sh" %command%`. Standalone is Windows-only for now.
