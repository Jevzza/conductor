-- Playlists come from the Conductor app (playlists.txt: "name|ready|total" per line).
local function read_playlists()
	local out = {}
	local io_ = Mods and Mods.lua and Mods.lua.io
	local f = io_ and io_.open([[..\mods\conductor\data\playlists.txt]], "r")
	if f then
		for line in f:lines() do
			local name, ready, total = line:match("^(.-)|(%d+)|(%d+)")
			if name and name ~= "" then
				out[#out + 1] = { name = name, ready = tonumber(ready), total = tonumber(total) }
			end
		end
		f:close()
	end
	if #out == 0 then out[1] = { name = "(none yet - add one below)", ready = 0, total = 0 } end
	-- DMF dropdowns need at least 2 choices (2026-11-24: one playlist = the whole options page failed);
	-- the app ignores a name it doesn't have
	if #out == 1 then out[2] = { name = "(add another playlist below)", ready = 0, total = 0 } end
	return out
end

local loc = {
	mod_title = {
		en = "Conductor (bridge)",
	},
	mod_description = {
		en = "Streams Darktide's music state to the Conductor app so it can score the game with your own playlist: calm while you explore, building into fights, hordes and bosses. For the best result, mix your playlist: a few calm songs, plenty with build-ups and drops, and some that stay intense for hordes and bosses. Turn in-game music volume to 0.",
	},
	auto_start = {
		en = "Start Conductor with the game",
	},
	auto_start_desc = {
		en = "Launch the Conductor music app in the background when Darktide starts. It closes itself when the game closes.",
	},
	mute_game_music = {
		en = "Replace game music",
	},
	mute_game_music_desc = {
		en = "While Conductor is playing, silence Darktide's own music. Your music volume slider then controls Conductor instead. If Conductor stops, the game's music comes back.",
	},
	level = {
		en = "Conductor level",
	},
	level_desc = {
		en = "Fine-tune Conductor against the game. 100 = follow your Master and Music sliders exactly; raise above 100 to make your music louder, lower it to sit further back.",
	},
	duck_dialogue = {
		en = "Lower music under dialogue",
	},
	duck_dialogue_desc = {
		en = "Dip the music a little while the mission giver is talking (briefings, objective calls). Combat barks never duck the music.",
	},
	duck_voice_chat = {
		en = "Lower music under voice chat",
	},
	duck_voice_chat_desc = {
		en = "Dip the music while teammates are talking on voice chat (not when you talk).",
	},
	downvote_song = {
		en = "Downvote current song",
	},
	downvote_song_desc = {
		en = "Never play this song again in this playlist, and move on to another song now. Chat confirms the song's name. Downvoted songs are listed at the bottom of this page, per playlist, with an X to bring a song back.",
	},
	show_hud = {
		en = "Show the Conductor HUD",
	},
	show_hud_desc = {
		en = "Off by default. Shows what the Conductor is doing while you play: a timeline across the top of the screen (crowd level, game moments, the song and its parts, drums / bass / melody levels, planned moves) and its latest decisions under the kill feed, plus the playlist download bar. Only you see it. Chat messages are not part of it.",
	},
	toggle_hud = {
		en = "Toggle the Conductor HUD",
	},
	toggle_hud_desc = {
		en = "Show or hide the Conductor HUD with a key.",
	},
	downvoted_songs = {
		en = "Downvoted songs",
	},
	echo_states = {
		en = "Show music changes in chat",
	},
	echo_states_desc = {
		en = "Print what the music is doing and why: the fight phase (calm, skirmish, horde, peak, Valkyrie, hub) and each song or part change.",
	},
	param_interval = {
		en = "Parameter update interval (s)",
	},
	param_interval_desc = {
		en = "How often continuous values (health, enemy count, attack intensity) are sent.",
	},
}

loc.playlist = { en = "Playlist" }
loc.playlist_desc = { en = "Which music folder Conductor plays from. To use your own songs, put them in a new folder inside mods/conductor/data/playlists - it shows up here (after a game restart) marked not processed; pick it and the app gets its songs ready. The Next playlist key switches straight away." }
loc.next_playlist = { en = "Next playlist" }
loc.add_playlist = { en = "Add playlist (Spotify link)" }
loc.add_playlist_desc = { en = "Paste a Spotify playlist link and press Enter. The Conductor app downloads it with spotDL, gets every song ready (a progress bar shows on screen) and switches to it when it's done. It appears in the playlist list after a game restart." }
loc.add_playlist_placeholder = { en = "https://open.spotify.com/playlist/..." }
loc.add_youtube = { en = "Add playlist (YouTube Music link)" }
loc.add_youtube_desc = { en = "Paste a YouTube Music (or YouTube) playlist link and press Enter. The Conductor app downloads it, gets every song ready (a progress bar shows on screen) and switches to it when it's done." }
loc.add_youtube_placeholder = { en = "https://music.youtube.com/playlist?list=..." }
loc.redo_songs = { en = "Redo older songs with the better splitter" }
loc.redo_songs_desc = { en = "Songs you add now have their drums, bass and melody separated more cleanly than before v0.7. Turn this on to redo the songs you already had. It needs a graphics card and takes roughly half a minute per song, longer on older cards; the first time it downloads 700 MB. It runs in the menus and the Mourningstar, stops during missions and carries on afterwards. You hear the redone songs from the next game start." }
loc.direction = { en = "Gameplay music direction" }
loc.direction_desc = { en = "Who decides when the music changes during missions. Conductor: anticipates fights, follows enemy numbers and changes songs as fights escalate. Native game: follows Darktide's own music states exactly, just with your music. Menus, hub, loadout and loading screens work the same either way." }
loc.direction_conductor = { en = "Conductor" }
loc.direction_native = { en = "Native game" }
loc.next_playlist_desc = { en = "Switch to the next playlist now. Chat confirms the name and how many songs it has." }
for i, pl in ipairs(read_playlists()) do
	local label = pl.name
	if pl.total > 0 and pl.ready == 0 then
		label = string.format("%s (%d songs, not processed - pick to process)", pl.name, pl.total)
	elseif pl.total > 0 and pl.ready < pl.total then
		label = string.format("%s (%d of %d ready)", pl.name, pl.ready, pl.total)
	elseif pl.total > 0 then
		label = string.format("%s (%d songs)", pl.name, pl.total)
	end
	loc["playlist_opt_" .. i] = { en = label }
end

return loc
