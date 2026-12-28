**Install:** download `conductor.zip`, unzip it into `<Darktide>\mods\` (you get `mods\conductor`), add `conductor` to your mod load order, start the game. See INSTALL.md, which also covers Linux.

**Updating from v0.6:** close the game and the standalone window, then copy the new `conductor` folder over the old one. Keep `mods\conductor\data` (your playlists, processed songs and settings). Songs you already have keep working as they are; to give them the better splitter too, turn on **Redo older songs with the better splitter** on the options page.

You need a graphics card with 8 GB of memory or more: NVIDIA (GTX 16 / RTX 20 or newer), or AMD Radeon RX 7000 / 9000 on Linux.

### New
- **A new neural net that taught itself by practising.** It played recorded missions over and over, and one score sheet told it how well the music fitted. In a blind listening test with the same songs on both sides, it was picked over the net before it in 4 of the 5 clips that had a winner.
- **A better song splitter.** Conductor turns the drums, bass and melody of a song up and down, and those parts now come out much cleaner.
  - New songs get it automatically. It downloads once (700 MB) and adds roughly half a minute per song, longer on older cards.
  - Songs you already have are redone only if you turn that on. It runs in the menus and the Mourningstar, stops during missions and carries on afterwards. You hear the redone songs from the next game start.
  - A song whose bass comes out thin keeps the older split, and so does everything on a PC where the new splitter can't run.
- **Better blends to choose from.** The net can now roll off a song's lows or highs during a blend, use 6-bar blends, and let the drums, bass or melody carry on through a short join.
- **The next song is introduced.** Song changes get longer lead-ins, and two intense parts can be joined by one bar of drums.
- **Missing Spotify songs are looked up on YouTube Music** when Spotify stops answering.
- **Advice on what makes a good playlist,** in INSTALL.md and on the options page. The Conductor logo is there too.

### Fixed
- **The music jumped around in the hub.** While a calm song played, the net was never asked whether it wanted to change anything, so it kept moving. In replayed hub visits that's now about 1 change a minute instead of 4 to 5.
- **Calm music in the hub** also works with playlists that have few calm songs: songs that are at least half calm count, and if there are none, the calmest one plays.
- **Much less memory:** songs take half the space, blends no longer copy the whole song, and the net uses far less graphics memory.
- **Hits and inserts no longer raise the volume.**
- **The music stays on after a mod reload.**
- **A smaller first install:** one large package that only training used is gone.

### Good to know
- If you downloaded v0.7 before the better splitter was added, download it again: the version number is the same.
- The music can stay intense for a while after a fight has ended. That's the next thing being worked on.
- The new net has been tested in replayed missions, with little time in live games so far. If something sounds wrong, please open an issue.
