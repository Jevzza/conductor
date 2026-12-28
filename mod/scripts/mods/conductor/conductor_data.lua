local mod = get_mod("conductor")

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

local lists = read_playlists()
local playlist_options = {}
for i, pl in ipairs(lists) do
	playlist_options[i] = { text = "playlist_opt_" .. i, value = pl.name }
end

-- Downvoted songs (the app writes %TEMP%\conductor_downvotes.txt: "id|playlist|title" per line).
-- This must never throw at game start: a DMF validation error takes the whole options page down, so any problem
-- here leaves the section out.
local function read_downvotes()
	local rows, seen, text = {}, {}, ""
	pcall(function()
		local os_ = Mods and Mods.lua and Mods.lua.os
		local io_ = Mods and Mods.lua and Mods.lua.io
		local dir = os_ and (os_.getenv("TEMP") or os_.getenv("TMP"))
		local f = io_ and dir and io_.open(dir .. "\\conductor_downvotes.txt", "r")
		if not f then return end
		text = f:read("*a") or ""
		f:close()
		for line in text:gmatch("[^\r\n]+") do
			local id, playlist, title = line:match("^(%x%x%x%x%x%x%x%x)|([^|]*)|(.*)$")
			if id and playlist ~= "" and title ~= "" and not seen[id] then
				seen[id] = true
				rows[#rows + 1] = { id = id, playlist = playlist, title = title }
			end
		end
	end)
	return rows, text
end

local function name_hash(s)                 -- a playlist's setting id: "A B" and "A_B" must not collide
	local h = 5381
	for i = 1, #s do h = (h * 33 + s:byte(i)) % 4294967296 end
	return string.format("%08x", h)
end

local function downvote_section(rows)
	if #rows == 0 then return nil end
	local order, by, used = {}, {}, {}
	for _, r in ipairs(rows) do
		if not by[r.playlist] then by[r.playlist] = {}; order[#order + 1] = r.playlist end
		table.insert(by[r.playlist], r)
	end
	local lists_ = {}
	for _, pl in ipairs(order) do
		local songs = {}
		for _, r in ipairs(by[pl]) do
			songs[#songs + 1] = {
				setting_id    = "dv_song_" .. r.id,
				type          = "button",
				localize      = false,
				title         = r.title,
				tooltip       = "Press X to bring this song back into " .. pl .. ".",
				button_text   = "X",
				function_name = "undownvote_" .. r.id,
			}
		end
		local id, n = "dv_open_" .. name_hash(pl), 0
		while used[id] do n = n + 1; id = "dv_open_" .. name_hash(pl) .. "_" .. n end
		used[id] = true
		lists_[#lists_ + 1] = {
			setting_id    = id,
			type          = "checkbox",
			localize      = false,
			title         = string.format("%s (%d)", pl, #songs),
			tooltip       = "On: show this playlist's downvoted songs. Off: hide them.",
			default_value = false,
			sub_widgets   = songs,
		}
	end
	return { setting_id = "downvoted_songs", type = "group", sub_widgets = lists_ }
end

mod._dv_rows, mod._dv_text = read_downvotes()
local dv_section = nil
do
	local ok, sec = pcall(downvote_section, mod._dv_rows)
	if ok then dv_section = sec else mod._dv_rows, mod._dv_text = {}, "" end
end

local data = {
	allow_rehooking = true,   -- DMF reads it here (lets the soft "reload" replace hooks)
	name         = mod:localize("mod_title"),
	description  = mod:localize("mod_description"),
	is_togglable = true,
	options = {
		widgets = {
			{
				setting_id    = "playlist",
				tooltip       = "playlist_desc",
				type          = "dropdown",
				default_value = lists[1].name,
				options       = playlist_options,
			},
			{
				setting_id       = "add_playlist",
				tooltip          = "add_playlist_desc",
				type             = "text",
				default_value    = "",
				placeholder_text = "add_playlist_placeholder",
				max_length       = 400,
			},
			{
				setting_id       = "add_youtube",
				tooltip          = "add_youtube_desc",
				type             = "text",
				default_value    = "",
				placeholder_text = "add_youtube_placeholder",
				max_length       = 400,
			},
			{
				setting_id    = "redo_songs",
				tooltip       = "redo_songs_desc",
				type          = "checkbox",
				default_value = false,
			},
			{
				setting_id    = "direction",
				tooltip       = "direction_desc",
				type          = "dropdown",
				default_value = "conductor",
				options       = {
					{ text = "direction_conductor", value = "conductor" },
					{ text = "direction_native",    value = "native" },
				},
			},
			{
				setting_id      = "next_playlist",
				tooltip         = "next_playlist_desc",
				type            = "keybind",
				keybind_trigger = "pressed",
				keybind_type    = "function_call",
				function_name   = "next_playlist",
				default_value   = {},
			},
			{
				setting_id      = "downvote_song",
				tooltip         = "downvote_song_desc",
				type            = "keybind",
				keybind_trigger = "pressed",
				keybind_type    = "function_call",
				function_name   = "downvote_song",
				default_value   = {},    -- unbound: the player binds it
			},
			{
				setting_id    = "auto_start",
				tooltip       = "auto_start_desc",
				type          = "checkbox",
				default_value = true,
			},
			{
				setting_id    = "mute_game_music",
				tooltip       = "mute_game_music_desc",
				type          = "checkbox",
				default_value = true,
			},
			{
				setting_id      = "level",
				tooltip         = "level_desc",
				type            = "numeric",
				default_value   = 80,
				range           = { 0, 200 },
				decimals_number = 0,
			},
			{
				setting_id    = "duck_dialogue",
				tooltip       = "duck_dialogue_desc",
				type          = "checkbox",
				default_value = true,
			},
			{
				setting_id    = "duck_voice_chat",
				tooltip       = "duck_voice_chat_desc",
				type          = "checkbox",
				default_value = true,
			},
			{
				setting_id    = "show_hud",
				tooltip       = "show_hud_desc",
				type          = "checkbox",
				default_value = false,   -- off unless the player turns it on (a new id: a saved value of the old ai_strip / visualiser must not carry over)
			},
			{
				setting_id      = "toggle_hud",
				tooltip         = "toggle_hud_desc",
				type            = "keybind",
				keybind_trigger = "pressed",
				keybind_type    = "function_call",
				function_name   = "toggle_hud",
				default_value   = {},
			},
			{
				setting_id    = "echo_states",
				tooltip       = "echo_states_desc",
				type          = "checkbox",
				default_value = false,
			},
			{
				setting_id    = "param_interval",
				tooltip       = "param_interval_desc",
				type          = "numeric",
				default_value = 0.5,
				range         = { 0.1, 5 },
				decimals_number = 1,
				step_size_value = 0.1,
			},
		},
	},
}

if dv_section then table.insert(data.options.widgets, dv_section) end
return data
