--[[
	Conductor — Darktide bridge.

	This is the ONLY game-specific code in Conductor. It makes no musical decisions.
	It observes what Darktide tells its own music system (Wwise) and streams it, as
	JSON lines, to a file the Conductor core tails:

		%TEMP%\conductor_events.jsonl

	Event kinds (protocol v1):
		hello   {game, protocol}                       — bridge (re)started, file truncated
		state   {group, value}                         — a Wwise state group changed value
		stinger {event}                                — a one-shot music event fired
		param   {name, value}                          — a continuous music parameter (throttled)
		user    {action="rate", value=1|-1}            — player pressed thumbs up / down

	Where the data comes from:
		WwiseGameSyncManager:_set_state(group, state) is called every frame for every
		music state group (music_game_state, music_combat, music_zone, music_objective,
		event_intensity, minion_aggro_intensity, player_state, ...). We de-duplicate and
		only emit changes.
		WwiseWorld.set_global_parameter feeds player_health, player_attack_intensity,
		player_locked_in_melee, minion_counter_global.
		WwiseWorld.trigger_resource_event with a path under /music/ is a stinger.
]]

local mod = get_mod("conductor")

local PROTOCOL = 1
local MUSIC_PARAMS = {
	player_health          = true,
	player_attack_intensity = true,
	player_locked_in_melee = true,
	minion_counter_global  = true,
}

-- ─── Output file ─────────────────────────────────────────────────────────────

local _io = Mods and Mods.lua and Mods.lua.io
local _os = Mods and Mods.lua and Mods.lua.os
local temp_dir = (_os and (_os.getenv("TEMP") or _os.getenv("TMP"))) or "C:\\Windows\\Temp"
local OUT_PATH = temp_dir .. "\\conductor_events.jsonl"

local _file = nil
local _seq = 0

local function json_escape(s)
	return (tostring(s):gsub('[%c"\\]', function(c)
		if c == '"' then return '\\"' end
		if c == "\\" then return "\\\\" end
		return string.format("\\u%04x", string.byte(c))
	end))
end

local function json_value(v)
	local tv = type(v)
	if tv == "number" then
		if v ~= v or v == math.huge or v == -math.huge then return "null" end
		return string.format("%.4g", v)
	elseif tv == "boolean" then
		return v and "true" or "false"
	elseif v == nil then
		return "null"
	end
	return '"' .. json_escape(v) .. '"'
end

local function game_time()
	local ok, t = pcall(function() return Managers.time:time("main") end)
	return ok and t or nil
end

local function emit(kind, fields)
	if not _file then return end
	_seq = _seq + 1
	local parts = { '"k":' .. json_value(kind), '"seq":' .. _seq }
	local t = game_time()
	if t then parts[#parts + 1] = '"t":' .. json_value(t) end
	for key, value in pairs(fields) do
		parts[#parts + 1] = '"' .. key .. '":' .. json_value(value)
	end
	_file:write("{" .. table.concat(parts, ",") .. "}\n")
	_file:flush()
end

local function open_output()
	if not _io then
		mod:echo("[Conductor] Mods.lua.io unavailable — cannot reach the Conductor app.")
		return
	end
	if _file then pcall(function() _file:close() end) end
	-- Never lose a session: keep the previous log as a timestamped archive (the Conductor app
	-- moves archives into its recordings folder).
	pcall(function()
		local old = _io.open(OUT_PATH, "r")
		if old then
			local size = old:seek("end")
			old:close()
			if size and size > 0 and _os and _os.rename then
				local stamp = (_os.time and _os.time()) or 0
				_os.rename(OUT_PATH, temp_dir .. "\\conductor_events_" .. tostring(stamp) .. ".jsonl")
			end
		end
	end)
	_file = _io.open(OUT_PATH, "w")
	if not _file then
		mod:echo("[Conductor] Could not open " .. OUT_PATH)
		return
	end
	_seq = 0
	emit("hello", { game = "darktide", protocol = PROTOCOL })
end

-- ─── State tracking ──────────────────────────────────────────────────────────

local _last_state = {}     -- group -> value we last emitted
local _last_param = {}     -- name -> value we last emitted
local _pending_param = {}  -- name -> latest value not yet emitted
local _param_timer = 0

local function resend_snapshot()
	for group, value in pairs(_last_state) do
		emit("state", { group = group, value = value })
	end
end

mod:hook_safe("WwiseGameSyncManager", "_set_state", function(_self, group_name, new_state)
	if not mod:is_enabled() then return end
	if _last_state[group_name] == new_state then return end
	_last_state[group_name] = new_state
	emit("state", { group = group_name, value = new_state })
	if group_name == "music_game_state" and mod._apply_mute then pcall(mod._apply_mute) end   -- cutscene in/out now, not next second
end)

mod:hook_safe("WwiseWorld", "set_global_parameter", function(_wwise_world, name, value)
	if MUSIC_PARAMS[name] then
		_pending_param[name] = value
	end
end)

mod:hook_safe("WwiseWorld", "trigger_resource_event", function(_wwise_world, event_name)
	if not mod:is_enabled() or type(event_name) ~= "string" then return end
	if event_name:find("/music/", 1, true) then
		emit("stinger", { event = event_name })
	elseif mod._signal_sound then
		mod._signal_sound(event_name)
	end
end)

-- 2026-12-01: possible early warnings, recorded only (nothing acts on them yet): sounds that may come before a horde
-- or a boss, and the name of each spoken line. A name is checked once and remembered; at most one line per name per 2 s.
do
	local WORDS = { "horde", "monster", "boss", "chaos_spawn", "plague_ogryn", "beast_of_nurgle", "daemonhost", "ambush", "alarm", "siren", "stinger", "warning", "mutator" }
	local wanted, last, count, window = {}, {}, 0, 0
	local function allowed(key)
		local t = game_time() or 0
		if t < window or t - window >= 10 then window, count = t, 0 end
		if count >= 40 then return false end                       -- never more than 40 lines in 10 s
		if last[key] and t >= last[key] and t - last[key] < 2 then return false end
		last[key] = t
		count = count + 1
		return true
	end
	mod._signal_sound = function(name)
		local w = wanted[name]
		if w == nil then
			w = false
			for i = 1, #WORDS do
				if name:find(WORDS[i], 1, true) then w = true; break end
			end
			wanted[name] = w
		end
		if w and allowed(name) then emit("sound", { event = name }) end
	end
	mod:hook_safe("DialogueSystemSubtitle", "add_playing_localized_dialogue", function(_self, a, b, _c, _d, e)
		if not mod:is_enabled() then return end
		pcall(function()
			local dialogue, speaker
			if type(a) == "table" then dialogue, speaker = a, e else speaker, dialogue = a, b end
			local name = type(dialogue) == "table" and (dialogue.name or dialogue.currently_playing_subtitle)
			if type(name) == "string" and allowed("vo:" .. name) then
				emit("vo", { line = name, category = tostring(dialogue.category or ""), speaker = tostring(speaker or "") })
			end
		end)
	end)
end

-- Never ask for the local player before the network is up: that crashes the ENGINE (pcall can't catch it).
local function _safe_local_player()
	local pm = Managers.player
	if not pm or not pm.local_player_safe then return nil end
	if not (Managers.state and Managers.state.extension) then return nil end   -- only once in a game world
	return pm:local_player_safe(1)
end

-- ─── Extra telemetry (dev data for tuning the music; every piece guarded) ─────────
-- enemies near me by type/distance, arrivals of specials/elites/monsters, my movement,
-- kills, toughness, ability use, team state, and mission metadata once per mission.
local _tel = { kills = {}, seen = {} }
local function _breed_of(unit)
	local ok, breed = pcall(function() return ScriptUnit.extension(unit, "unit_data_system"):breed() end)
	if not ok or not breed then return "other", nil end
	local tags = breed.tags or {}
	if tags.monster then return "monster", breed.name end
	if tags.special then return "special", breed.name end
	if tags.elite then return "elite", breed.name end
	if tags.horde then return "horde", breed.name end
	return "other", breed.name
end

local _tel_errs = {}
local function guard(name, fn)
	local ok, err = pcall(fn)
	if not ok and not _tel_errs[name] then
		_tel_errs[name] = true
		emit("tele_err", { where = name, err = tostring(err) })      -- once per block, to fix it
	end
end

local function _note_kill(now)
	_tel.kills[#_tel.kills + 1] = now
end

pcall(function()
	mod:hook_safe("AttackReportManager", "add_attack_result", function(_self, _dp, _attacked, attacking_unit, _dir, _pos, _weak, _dmg, attack_result)
		local me = _safe_local_player()
		if attack_result == "died" and me and attacking_unit == me.player_unit then _note_kill(game_time() or 0) end
	end)
	mod:hook_safe("AttackReportManager", "rpc_add_attack_result", function(_self, _ch, _dp, _a, _alu, _b, _dir, _pos, _weak, _dmg, attack_result_id)
		local res = NetworkLookup and NetworkLookup.attack_results and NetworkLookup.attack_results[attack_result_id]
		if res == "died" then _note_kill(game_time() or 0) end     -- reports sent to me are my own attacks
	end)
end)

-- A unit's position as plain numbers, read fresh from the engine (nil if it's gone). Engine calls only on live units.
mod._xyz = function(u)
	if not u or not ALIVE[u] or not Unit.alive(u) then return nil end
	local v = Unit.world_position(u, 1)
	if not v then return nil end
	return v.x, v.y, v.z
end

-- Enemies as GROUPS (2026-12-01): enemies that appear together are one group, followed through ONE of them (its
-- leader), so a horde of 40 costs one position read. Counts and deaths come from tables the game already keeps. A few
-- members are spot-checked each time and split off if they've wandered. A group counts for less as it reaches me.
-- Straight lines, so walls and floors make arrival early.
do
	local RANGE, ARRIVE, JOIN, STRAY = 90, 6, 9, 15      -- metres
	local NEW_MAX, AUDIT = 30, 6                         -- position reads per scan: newcomers, spot checks
	local group_of = setmetatable({}, { __mode = "k" })  -- unit -> its group
	local breed = setmetatable({}, { __mode = "k" })
	local groups, next_id, audit_at, map_at, last_now = {}, 1, 0, -1, -1
	local order = {}
	local function new_group(u, x, y, z, now, kind)
		local g = { id = next_id, leader = u, x = x, y = y, z = z, t = now, first = now, v = 0, n = 0, kind = kind }
		next_id = next_id + 1
		groups[#groups + 1] = g
		group_of[u] = g
		return g
	end
	local function place(u, x, y, z, now, kind, young)   -- into a group close by (a young one if asked), or a new one
		if kind ~= "monster" then
			local best, bd = nil, JOIN * JOIN
			for i = 1, #groups do
				local g = groups[i]
				if g.kind ~= "monster" and (not young or now - g.first <= 4) then
					local d = (g.x - x) ^ 2 + (g.y - y) ^ 2 + (g.z - z) ^ 2
					if d < bd then best, bd = g, d end
				end
			end
			if best then group_of[u] = best; return best end
		end
		return new_group(u, x, y, z, now, kind)
	end
	mod._enemy_scan = function(list, px, py, pz, now)
		if now < last_now then                            -- a new level: start over
			groups, group_of = {}, setmetatable({}, { __mode = "k" })
		end
		last_now = now
		local reads, added, fresh, total = 0, 0, 0, 0
		for i = 1, #groups do local g = groups[i]; g.n, g.spare, g.seen = 0, nil, false end
		for i = 1, #list do
			local u = list[i]
			if u and (HEALTH_ALIVE == nil or HEALTH_ALIVE[u]) and ALIVE[u] then
				total = total + 1
				local g = group_of[u]
				if not g and added < NEW_MAX then         -- just appeared
					local x, y, z = mod._xyz(u)
					reads, added = reads + 1, added + 1
					if x then
						local b = breed[u]
						if not b then local kind, name = _breed_of(u); b = { kind, name }; breed[u] = b end
						g = place(u, x, y, z, now, b[1], true)
						local d = math.sqrt((x - px) ^ 2 + (y - py) ^ 2 + (z - pz) ^ 2)
						if d <= 60 and (b[1] == "special" or b[1] == "elite" or b[1] == "monster") then
							emit("game", { event = "enemy_near", kind = b[1], breed = b[2], dist = math.floor(d) })
						end
					end
				end
				if g then
					g.n = (g.n or 0) + 1
					if u == g.leader then g.seen = true else g.spare = g.spare or u end
				end
			end
		end
		-- spot checks: a few followers per scan, round and round the list
		local m = #list
		for _ = 1, math.min(AUDIT, m) do
			audit_at = audit_at % m + 1
			local u = list[audit_at]
			local g = u and group_of[u]
			if g and u ~= g.leader and (HEALTH_ALIVE == nil or HEALTH_ALIVE[u]) then
				local x, y, z = mod._xyz(u)
				reads = reads + 1
				local far2 = x and (x - g.x) ^ 2 + (y - g.y) ^ 2 + (z - g.z) ^ 2
				if x and far2 <= STRAY * STRAY and g.d then      -- how far ahead of or behind the leader the others are
					local ahead = g.d - math.sqrt((x - px) ^ 2 + (y - py) ^ 2 + (z - pz) ^ 2)
					g.lead = g.lead and 0.85 * g.lead + 0.15 * ahead or ahead
					g.sprd = g.sprd and 0.85 * g.sprd + 0.15 * math.abs(ahead - g.lead) or 2
				end
				if x and far2 > STRAY * STRAY then
					g.n = g.n - 1
					local h = place(u, x, y, z, now, g.kind, false)
					h.n = (h.n or 0) + 1
					if u == h.leader then h.seen = true end
				end
			end
		end
		-- leaders: where each group is and when it gets here
		local no, n10, n20, n40, n70, closing, vsum, off = 0, 0, 0, 0, 0, 0, 0, 0
		local mon_d, mon_eta, nearest, coming = 999, 99, 999, 0
		local keep = {}
		for i = 1, #groups do
			local g = groups[i]
			if not g.seen and g.spare then g.leader, g.seen = g.spare, true; g.t = now; g.jump = true end
			if g.n > 0 and g.seen then
				keep[#keep + 1] = g
				local far = g.d and g.d > RANGE
				if not far or now - g.t >= 2 then
					local x, y, z = mod._xyz(g.leader)
					reads = reads + 1
					if x then
						local d = math.sqrt((x - px) ^ 2 + (y - py) ^ 2 + (z - pz) ^ 2)
						if g.d and now > g.t and not g.jump and now - g.t <= 3 then
							local v = (g.d - d) / (now - g.t)
							if v > 20 or v < -20 then v = 0 end
							g.v = g.m and 0.5 * g.v + 0.5 * v or v
							g.m = true
						end
						g.x, g.y, g.z, g.d, g.t, g.jump = x, y, z, d, now, nil
					end
				end
				local d = g.d or 999
				if now - g.first <= 5 then fresh = fresh + g.n end
				if d <= RANGE then
					if d < nearest then nearest = d end
					if d <= 10 then n10 = n10 + g.n end
					if d <= 20 then n20 = n20 + g.n end
					if d <= 40 then n40 = n40 + g.n end
					if d <= 70 then n70 = n70 + g.n end
					if math.abs(g.z - pz) > 5 then off = off + g.n end
					g.eta = 99
					if d <= ARRIVE then g.eta = 0
					elseif g.v > 1 then g.eta = math.min(99, (d - ARRIVE) / g.v); closing = closing + g.n; vsum = vsum + g.v * g.n end
					g.w = g.n * math.max(0, math.min(1, (d - ARRIVE) / 10))        -- what it still counts for
					coming = coming + (g.eta > 0 and g.eta < 99 and g.w or 0)
					no = no + 1
					order[no] = g
					if g.kind == "monster" then mon_d, mon_eta = math.min(mon_d, d), math.min(mon_eta, g.eta) end
				end
			end
		end
		groups = keep
		for i = no + 1, #order do order[i] = nil end
		table.sort(order, function(a, b) return a.eta < b.eta end)
		local at = function(k)                             -- seconds until the k-th enemy is here: a group arrives spread out
			local c = 0                                    -- around its middle, not all at its leader's moment
			for i = 1, no do
				local g = order[i]
				if g.eta >= 99 then return 99 end
				if c + g.n >= k then
					if g.eta <= 0 or g.v <= 1 then return g.eta end
					local frac = g.n > 1 and (k - c - 1) / (g.n - 1) or 0.5
					return math.max(0, g.eta + ((frac - 0.5) * 4 * (g.sprd or 0) - (g.lead or 0)) / g.v)
				end
				c = c + g.n
			end
			return 99
		end
		local r = function(v) return math.floor(v * 10 + 0.5) / 10 end
		local p = _pending_param
		p.foe_known, p.foe_70, p.foe_10, p.foe_20, p.foe_40, p.foe_nearest = total, n70, n10, n20, n40, r(nearest)
		p.foe_closing, p.foe_speed, p.foe_new5, p.foe_offlevel = closing, closing > 0 and r(vsum / closing) or 0, fresh, off
		p.foe_groups, p.foe_coming, p.foe_reads = #groups, r(coming), reads
		p.eta_1, p.eta_5, p.eta_10, p.eta_20 = r(at(1)), r(at(5)), r(at(10)), r(at(20))
		p.eta_bulk = n70 >= 6 and r(at(math.ceil(n70 / 2))) or 99
		p.mon_dist, p.mon_eta = r(mon_d), r(mon_eta)
		-- one short line a second for the top-down replay: me, then each group as x,y,count,seconds away,kind
		if now - map_at >= 1 and no > 0 or now - map_at >= 3 or now < map_at then
			map_at = now
			local s = {}
			for i = 1, math.min(no, 24) do
				local g = order[i]
				s[i] = string.format("%d,%d,%d,%d,%s", math.floor(g.x), math.floor(g.y), g.n, math.floor(g.eta), string.sub(g.kind or "o", 1, 1))
			end
			emit("map", { me = string.format("%d,%d,%d", math.floor(px), math.floor(py), math.floor(pz)), g = table.concat(s, ";") })
		end
	end
end

local function telemetry_tick()
	local now = game_time()
	local player = Managers.player and _safe_local_player()
	local unit = player and player.player_unit
	if not now or not unit or not ALIVE[unit] then return end
	local px, py, pz = mod._xyz(unit)
	if not px then return end
	-- movement
	guard("movement", function()
		if _tel.lx and _tel.last_t and now > _tel.last_t then
			_pending_param.speed = math.sqrt((px - _tel.lx) ^ 2 + (py - _tel.ly) ^ 2 + (pz - _tel.lz) ^ 2) / (now - _tel.last_t)
		end
		_tel.lx, _tel.ly, _tel.lz, _tel.last_t = px, py, pz, now
	end)
	-- 2026-12-01: where the enemies are, who is closing on me and when they get here. (The old block compared
	-- POSITION_LOOKUP vectors that had expired by the time a mod runs: it failed on the first enemy of every mission.)
	guard("enemies", function()
		local side = Managers.state.extension:system("side_system").side_by_unit[unit]
		mod._enemy_scan(side:relation_units("enemy") or {}, px, py, pz, now)
	end)
	-- kills in the last 5 s
	guard("kills", function()
		local keep, k5 = {}, 0
		for _, t in ipairs(_tel.kills) do
			if now - t <= 5 then keep[#keep + 1] = t; k5 = k5 + 1 end
		end
		_tel.kills = keep
		_pending_param.kills_5s = k5
	end)
	-- toughness
	guard("toughness", function()
		local ext = ScriptUnit.has_extension(unit, "toughness_system")
		if ext then _pending_param.toughness = 100 * (ext:current_toughness_percent() or 0) end
	end)
	-- combat ability used (charges went down)
	guard("ability", function()
		local ext = ScriptUnit.has_extension(unit, "ability_system")
		if not ext then return end
		local ch = ext:remaining_ability_charges("combat_ability")
		if ch and _tel.charges and ch < _tel.charges then emit("game", { event = "ability" }) end
		_tel.charges = ch
	end)
	-- team: standing / down, humans / bots, nearest teammate
	guard("team", function()
		local standing, down, humans, bots, nearest = 0, 0, 0, 0, 999
		for _, p in pairs(Managers.player:players()) do
			local ok_h, human = pcall(function() return p:is_human_controlled() end)
			if ok_h and human then humans = humans + 1 else bots = bots + 1 end
			local u = p.player_unit
			if u and ALIVE[u] then
				local st = ScriptUnit.extension(u, "unit_data_system"):read_component("character_state").state_name
				if st == "knocked_down" or st == "hogtied" or st == "dead" or st == "netted" or st == "pounced"
					or st == "consumed" or st == "grabbed" or st == "mutant_charged" or st == "ledge_hanging" then
					down = down + 1
				else
					standing = standing + 1
				end
				if u ~= unit then
					local ax, ay, az = mod._xyz(u)
					if ax then nearest = math.min(nearest, math.sqrt((ax - px) ^ 2 + (ay - py) ^ 2 + (az - pz) ^ 2)) end
				end
			else
				down = down + 1
			end
		end
		_pending_param.team_standing, _pending_param.team_down = standing, down
		_pending_param.humans, _pending_param.bots, _pending_param.nearest_ally = humans, bots, nearest
	end)
	-- mission metadata, once per mission
	guard("mission", function()
		local mm = Managers.state.mission
		local name = mm and mm:mission_name()
		if not name or name == _tel.mission then return end
		_tel.mission = name
		local info = { event = "mission", name = name }
		pcall(function() info.side_mission = mm:side_mission_name() end)
		pcall(function() info.challenge = Managers.state.difficulty:get_challenge() end)
		pcall(function() info.resistance = Managers.state.difficulty:get_resistance() end)
		pcall(function() info.havoc = Managers.state.difficulty:get_parsed_havoc_data() ~= nil end)
		pcall(function() info.circumstance = Managers.state.circumstance:circumstance_name() end)
		pcall(function() info.host = Managers.state.game_session:is_server() end)
		emit("game", info)
	end)
end

local _fps = { n = 0, t = 0, worst = 0 }
local function soft_reload()
	mod._soft_reload_pending = nil
	if mod.on_unload then pcall(mod.on_unload) end
	mod._soft_reloading = true
	local ok, err = pcall(Mods.file.dofile, "conductor/scripts/mods/conductor/conductor")
	mod._soft_reloading = nil
	if ok then
		mod:echo("[Conductor] reloaded (this mod only)")
	else
		mod:echo("[Conductor] reload FAILED: " .. tostring(err))
	end
end

mod.update = function(dt)
	if mod._soft_reload_pending then return soft_reload() end
	_fps.n, _fps.t, _fps.worst = _fps.n + 1, _fps.t + dt, math.max(_fps.worst, dt)
	if _fps.t >= 5 then                     -- frame rate, worst frame, and the most our telemetry cost (ms)
		_pending_param.fps = _fps.n / _fps.t
		_pending_param.worst_frame_ms = _fps.worst * 1000
		_pending_param.tele_ms = mod._tel_ms or 0
		_fps.n, _fps.t, _fps.worst, mod._tel_ms = 0, 0, 0, 0
	end
	if mod.check_dev_commands then mod.check_dev_commands(dt) end
	if mod.app_tick then mod.app_tick(dt) end
	if mod.duck_tick then mod.duck_tick(dt) end
	if mod.feedback_tick then mod.feedback_tick(dt) end
	if mod.addlist_tick then mod.addlist_tick(dt) end
	if mod.feed_tick then mod.feed_tick(dt) end
	_param_timer = _param_timer + dt
	local interval = mod:get("param_interval") or 0.5
	if _param_timer < interval then return end
	_param_timer = 0
	-- Proximity / pacing the game computes for its own music but never passes to Wwise:
	-- enemies aggroed near me, hordes near me, boss near me, the AI director's tension.
	pcall(function()
		local lp = _safe_local_player()
		local unit = lp and lp.player_unit
		local ext = unit and ScriptUnit.has_extension(unit, "music_parameter_system")
		if not ext then return end
		local b = function(x) return x and 1 or 0 end
		_pending_param.aggro_near = ext:num_aggroed_minions_near() or 0
		_pending_param.tension = ext:tension_percent() or 0
		_pending_param.horde_near = math.max(b(ext:ambush_horde_near()), b(ext:vector_horde_near()))
		_pending_param.boss_near = b(ext:boss_near())
	end)
	-- Anticipation: enemies physically near me, whether or not they've noticed me yet
	-- (-1 = the lookup isn't available on this client).
	local ok_near = pcall(function()
		local lp = _safe_local_player()
		local unit = lp and lp.player_unit
		if not unit then return end
		local bp = Managers.state.extension:system("broadphase_system").broadphase
		local side = Managers.state.extension:system("side_system").side_by_unit[unit]
		local names = side:relation_side_names("enemy")
		local pos = POSITION_LOOKUP[unit]
		mod._near_results = mod._near_results or {}
		table.clear(mod._near_results)
		_pending_param.enemies_8m = bp.query(bp, pos, 8, mod._near_results, names)
		table.clear(mod._near_results)
		_pending_param.enemies_20m = bp.query(bp, pos, 20, mod._near_results, names)
	end)
	if not ok_near then _pending_param.enemies_20m = -1 end
	local _c0 = _os and _os.clock and _os.clock()
	pcall(telemetry_tick)
	if _c0 then
		local ms = (_os.clock() - _c0) * 1000
		mod._tel_ms = math.max(mod._tel_ms or 0, ms)
	end
	for name, value in pairs(_pending_param) do
		local last = _last_param[name]
		if last == nil or math.abs(value - last) > 0.01 then
			_last_param[name] = value
			emit("param", { name = name, value = value })
		end
		_pending_param[name] = nil
	end
end

mod.on_enabled = function()
	resend_snapshot()
	if mod.on_setting_changed then mod.on_setting_changed() end
end

mod.on_unload = function()
	if _file then pcall(function() _file:close() end) end
	_file = nil
end

-- ─── Song ratings (thumbs up / down) ─────────────────────────────────────────
-- The bridge only forwards the press; the Conductor app owns the ratings. For chat feedback
-- we read the app's now-playing file: line 1 = title, line 2 = current rating (-1/0/1).

local STATUS_PATH = temp_dir .. "\\conductor_status.txt"

local function read_now_playing()
	if not _io then return nil end
	local f = _io.open(STATUS_PATH, "r")
	if not f then return nil end
	local title = f:read("*l")
	local rating = tonumber(f:read("*l") or "0") or 0
	f:close()
	if not title or title == "" then return nil end
	return title, rating
end

local function rate(value)
	if not mod:is_enabled() then return end
	local title, rating = read_now_playing()
	if not title then
		mod:echo("[Conductor] Nothing playing - is the Conductor app running?")
		return
	end
	emit("user", { action = "rate", value = value })
	-- The chat message comes from the app's confirmation (status line 4), so it always names
	-- the right song and the actual result. Watch for it for a few seconds.
	if mod.watch_feedback then mod.watch_feedback(3.0) end
end

-- ─── Confirmed feedback from the app → chat ──────────────────────────────────
local _feedback_seen = nil      -- last feedback id shown (nil = not yet baselined)
local _feedback_watch = 0

local function check_feedback()
	if not _io then return end
	local f = _io.open(STATUS_PATH, "r")
	if not f then return end
	f:read("*l"); f:read("*l"); f:read("*l")
	local line = f:read("*l")
	f:close()
	if not line then return end
	local id, text = line:match("^(%d+)|(.*)$")
	id = tonumber(id)
	if not id then return end
	if _feedback_seen == nil then
		_feedback_seen = id            -- first look after (re)load: don't repeat old messages
		return
	end
	if id ~= _feedback_seen then
		_feedback_seen = id
		if text and text ~= "" then
			mod:echo("[Conductor] " .. text)
			if mod._link_at and text:find("^Already") then     -- a link was refused: say so where it can be seen
				mod._link_at, mod._link_sent, mod.addlist = nil, nil, nil
				mod:notify("Conductor: " .. text)
			end
		end
		_feedback_watch = 0
	end
end

mod.watch_feedback = function(seconds)
	if _feedback_seen == nil then check_feedback() end
	_feedback_watch = seconds
end

-- ─── Music feed → chat ("Show music changes in chat") ───────────────────────────
-- The app writes %TEMP%\conductor_feed.txt: "id|text" lines (phase changes, song changes and
-- why). Show the ones newer than what we've seen; on (re)load, start from the newest.
local FEED_PATH = temp_dir .. "\\conductor_feed.txt"
local _feed_seen = nil
local _feed_timer = 0

local function feed_tick(dt)
	_feed_timer = _feed_timer + dt
	if _feed_timer < 0.5 or not _io then return end
	_feed_timer = 0
	local f = _io.open(FEED_PATH, "r")
	if not f then return end
	local newest = _feed_seen or 0
	local show = mod:is_enabled() and mod:get("echo_states") and _feed_seen ~= nil   -- 2026-12-07: silent when disabled
	for line in f:lines() do
		local id, text = line:match("^(%d+)|(.*)$")
		id = tonumber(id)
		if id and id > (_feed_seen or math.huge) and show then
			mod:echo("[Conductor] " .. text)
		end
		if id and id > newest then newest = id end
	end
	f:close()
	_feed_seen = newest
end

mod.feed_tick = feed_tick

mod.feedback_tick = function(dt)
	if _feedback_watch > 0 then
		_feedback_watch = _feedback_watch - dt
		check_feedback()
	end
end

mod.thumbs_up = function()
	rate(1)
end

mod.thumbs_down = function()
	rate(-1)
end

-- Rate the last music CHANGE (not the song): the app logs it for training
local function rate_change(value, action)
	if not mod:is_enabled() then return end
	if not read_now_playing() then
		mod:echo("[Conductor] Nothing playing - is the Conductor app running?")
		return
	end
	emit("user", { action = action or "rate_change", value = value })
	if mod.watch_feedback then mod.watch_feedback(3.0) end
end

mod.change_up = function()
	rate_change(1)
end

mod.change_down = function()
	rate_change(-1)
end

mod.timing_up = function()
	rate_change(1, "rate_timing")
end

mod.timing_down = function()
	rate_change(-1, "rate_timing")
end

local PLAYLISTS_TXT = [[..\mods\conductor\data\playlists.txt]]
local function read_playlist_names()
	local names = {}
	local f = _io and _io.open(PLAYLISTS_TXT, "r")
	if f then
		for line in f:lines() do
			local name = line:match("^(.-)|")
			if name and name ~= "" then names[#names + 1] = name end
		end
		f:close()
	end
	return names
end

-- The options dropdown is built from a table DMF keeps by reference and re-reads every time the
-- options view opens, so appending to it shows a newly added playlist without a game restart.
local function refresh_playlist_options()
	pcall(function()
		local dmf = get_mod("DMF")
		for _, mod_data in ipairs(dmf and dmf.options_widgets_data or {}) do
			if mod_data[1] and mod_data[1].mod_name == mod:get_name() then
				for i = 2, #mod_data do
					local w = mod_data[i]
					if w.setting_id == "playlist" and type(w.options) == "table" then
						local have = {}
						for _, o in ipairs(w.options) do have[o.value] = true end
						for _, n in ipairs(read_playlist_names()) do
							if not have[n] then w.options[#w.options + 1] = { text = n, value = n } end
						end
					end
				end
			end
		end
	end)
end
mod.refresh_playlist_options = refresh_playlist_options

-- Next playlist: cycle through the app's playlists.txt (read fresh, so new ones show up).
mod.next_playlist = function()
	if not mod:is_enabled() or not _io then return end
	local names = read_playlist_names()
	refresh_playlist_options()
	if #names < 2 then
		mod:echo("[Conductor] Only one playlist so far.")
		return
	end
	local cur, nxt = mod:get("playlist"), names[1]
	for i, n in ipairs(names) do
		if n == cur then nxt = names[i % #names + 1] end
	end
	mod:set("playlist", nxt, true)        -- on_setting_changed sends it; the app confirms in chat
	if mod.watch_feedback then mod.watch_feedback(4.0) end
end

-- ─── Dev command file (automated testing) ────────────────────────────────────
-- Write one command per line to %TEMP%\conductor_cmd.txt; checked once a second from
-- mod.update, so it works everywhere (hub, menus, missions), unlike HUD-driven watchers.
--   reload     reload all DMF mods (picks up code changes without restarting the game)
--   rate_up    same as pressing the thumbs-up keybind
--   rate_down  same as pressing the thumbs-down keybind
--   snapshot   re-send all current music states

local CMD_PATH = temp_dir .. "\\conductor_cmd.txt"
local _cmd_timer = 0

local function run_dev_command(cmd)
	if cmd == "reload" then
		-- 2026-12-07: reloading ALL mods crashed the game twice (other mods' UI packages unloaded while still in
		-- use). Reload only this mod: re-run its script in place (hooks are replaced via allow_rehooking).
		mod._soft_reload_pending = true
		emit("dev", { cmd = cmd, ok = true, soft = true })
	elseif cmd == "reload_all" then
		local mm = Managers and Managers.mod
		if mm then
			emit("dev", { cmd = cmd, ok = true })
			mm._reload_requested = true
		else
			emit("dev", { cmd = cmd, ok = false, err = "no Managers.mod" })
		end
	elseif cmd == "rate_up" then
		rate(1)
		emit("dev", { cmd = cmd, ok = true })
	elseif cmd == "rate_down" then
		rate(-1)
		emit("dev", { cmd = cmd, ok = true })
	elseif cmd == "snapshot" then
		resend_snapshot()
		emit("dev", { cmd = cmd, ok = true })
	elseif cmd == "disable" or cmd == "enable" then
		-- Kill switch: back to vanilla (game music on, app not relaunched), or undo that.
		local on = (cmd == "enable")
		mod:set("mute_game_music", on, true)
		mod:set("auto_start", on, true)
		if mod.on_setting_changed then mod.on_setting_changed("mute_game_music") end
		mod:echo(on and "[Conductor] Re-enabled." or "[Conductor] Disabled - game music restored.")
		emit("dev", { cmd = cmd, ok = true })
	else
		emit("dev", { cmd = cmd, ok = false, err = "unknown command" })
	end
end

local function check_dev_commands(dt)
	_cmd_timer = _cmd_timer + dt
	if _cmd_timer < 1 or not _io then return end
	_cmd_timer = 0
	local f = _io.open(CMD_PATH, "r")
	if not f then return end
	local cmds = {}
	for line in f:lines() do
		line = line:gsub("%s+$", "")
		if line ~= "" then cmds[#cmds + 1] = line end
	end
	f:close()
	if #cmds == 0 then return end
	local w = _io.open(CMD_PATH, "w")
	if w then w:close() end
	for _, cmd in ipairs(cmds) do
		local ok, e = pcall(run_dev_command, cmd)
		if not ok then emit("dev", { cmd = cmd, ok = false, err = tostring(e) }) end
	end
end

-- ─── App lifecycle, volume and game-music replacement ────────────────────────
-- The Conductor app is started silently (no console window) via ShellExecute. It writes a
-- heartbeat into the status file; only while that heartbeat is fresh do we mute Darktide's
-- own music, so a crashed or closed app can never leave you in silence.

local HEARTBEAT_STALE = 8          -- seconds without a heartbeat = app not running

local _ffi = Mods and Mods.lua and Mods.lua.ffi
local _shell32 = nil
if _ffi then
	pcall(_ffi.cdef, [[
		void* ShellExecuteA(void* hwnd, const char* op, const char* file, const char* params,
		                    const char* dir, int show);
		unsigned long GetCurrentDirectoryA(unsigned long n, char* buf);
	]])
	local ok, lib = pcall(_ffi.load, "shell32")
	if ok then _shell32 = lib end
end

-- Drop-in install: everything lives in this mod's folder (mods/conductor). The game runs from
-- binaries/, so the mod folder is ..\mods\conductor; made absolute for ShellExecute.
local function mod_dir()
	local base = ".."
	if _ffi then
		pcall(function()
			local buf = _ffi.new("char[?]", 1024)
			local n = _ffi.C.GetCurrentDirectoryA(1024, buf)
			if n > 0 and n < 1024 then base = _ffi.string(buf, n) .. [[\..]] end
		end)
	end
	return base .. [[\mods\conductor]]
end
local MOD_DIR = mod_dir()
local APP_DIR = MOD_DIR .. [[\app]]
local APP_EXE = MOD_DIR .. [[\runtime\python\python.exe]]   -- console python, launched hidden: its ffmpeg/pip children share the hidden console
local APP_ARGS = "-m conductor.boot"

-- Linux (Proton): Conductor runs natively, started by the Steam launch option
-- (mods/conductor/linux/launch.sh). Never start the Windows python inside Wine.
local ON_PROTON = false
if _ffi then
	ON_PROTON = pcall(function()
		_ffi.cdef("const char* wine_get_version(void);")
		local v = _ffi.load("ntdll").wine_get_version()
		assert(v ~= nil)
	end)
end
if not ON_PROTON and _os and _os.getenv("STEAM_COMPAT_DATA_PATH") then ON_PROTON = true end

local function now_unix()
	local ok, t = pcall(function() return _os and _os.time() end)
	return ok and t or nil
end

local function app_alive()
	if not _io then return false end
	local f = _io.open(STATUS_PATH, "r")
	if not f then return false end
	f:read("*l")
	mod._app_idle = f:read("*l") == "idle"
	local beat = tonumber(f:read("*l") or "")
	f:close()
	local now = now_unix()
	if not beat or not now then return beat ~= nil end
	return now - beat <= HEARTBEAT_STALE
end

local function launch_app()
	if ON_PROTON then
		if not mod._proton_told then
			mod._proton_told = true
			mod:echo("[Conductor] Linux: start Conductor with the Steam launch option - see mods/conductor/README.txt")
		end
		return false
	end
	if not _shell32 then
		mod:echo("[Conductor] Can't start the app automatically (ffi unavailable).")
		return false
	end
	local ok, r = pcall(_shell32.ShellExecuteA, nil, "open", APP_EXE, APP_ARGS, APP_DIR, 0)
	emit("dev", { cmd = "launch", ok = ok and true or false })
	return ok
end

local function user_sound(key, default)
	local ok, v = pcall(function() return Application.user_setting("sound_settings", key) end)
	if ok and type(v) == "number" then return v end
	return default
end

local _alive = false
local _muted = false
local _music_param = nil       -- last music slider value the game pushed to Wwise
local _last_volume = nil
local _app_timer = 0
local _launched_at = nil

-- 2026-12-08: cutscenes play the game's own score - Conductor steps aside (the app fades out on the same states).
-- mission_briefing is the Valkyrie LOADING screen, not a cutscene: Conductor keeps playing there (user 2026-12-12).
local CUTSCENE_STATES = { cinematic = true, cinematic_pot = true, mission_intro = true, victory = true, defeat = true }
local _cutscene = false
local function in_cutscene()
	if CUTSCENE_STATES[_last_state.music_game_state or ""] then return true end
	if _last_state.music_game_state == "mission_briefing" then return false end   -- whatever the cinematic manager says
	local cm = Managers and Managers.state and Managers.state.cinematic
	if cm and cm.is_playing then
		local ok, playing = pcall(cm.is_playing, cm)
		if ok and playing then return true end
	end
	return false
end

local function should_mute()
	return mod:is_enabled() and mod:get("mute_game_music") and _alive and not mod._app_idle and not _cutscene
end

-- Darktide applies the music slider with Wwise.set_parameter("options_music_slider", v).
-- While Conductor plays we pass 0 instead, leaving the saved setting untouched.
mod:hook("Wwise", "set_parameter", function(func, name, value, ...)
	if name == "options_music_slider" then
		_music_param = value
		if should_mute() then
			return func(name, 0, ...)
		end
	end
	return func(name, value, ...)
end)

local function apply_mute()
	local c = in_cutscene()
	if c ~= _cutscene then
		_cutscene = c
		emit("cutscene", { on = c })
	end
	local want = should_mute()
	if want == _muted then return end
	_muted = want
	local v = _music_param or user_sound("options_music_slider", 100)
	pcall(Wwise.set_parameter, "options_music_slider", v)   -- goes through the hook above
end

local function send_volume(force)
	local v = {
		master  = user_sound("option_master_slider", 100),
		music   = user_sound("options_music_slider", 100),
		level   = mod:get("level") or 100,
		enabled = mod:is_enabled() and true or false,
		playlist = mod:get("playlist"),
		direction = mod:get("direction") or "conductor",
	}
	local key = string.format("%s|%s|%s|%s|%s|%s", v.master, v.music, v.level, tostring(v.enabled),
		tostring(v.playlist), tostring(v.direction))
	if force or key ~= _last_volume then
		_last_volume = key
		emit("volume", v)
	end
end

local function app_tick(dt)
	_app_timer = _app_timer + dt
	if _app_timer < 1 then return end
	_app_timer = 0
	_alive = app_alive()
	if not _alive and mod:is_enabled() and mod:get("auto_start") then
		local t = now_unix() or 0
		if not _launched_at or t - _launched_at > 60 then   -- don't spam launches
			_launched_at = t
			launch_app()
		end
	end
	send_volume(false)
	apply_mute()
end

mod.app_tick = app_tick
mod._apply_mute = apply_mute

-- ─── Vanilla-style mixing: background mute + ducking ─────────────────────────
-- Background: the game's BackgroundMute sets the Wwise state options_mute_all = "true" when
-- the window loses focus (if "Mute in background" is on). We mirror exactly that decision.
local _bg_muted = false
mod:hook_safe("Wwise", "set_state", function(group, state)
	if group == "options_mute_all" then
		local muted = (state == "true")
		if muted ~= _bg_muted then
			_bg_muted = muted
			emit("focus", { muted = muted })
		end
	end
end)

-- Dialogue: only the mission giver (radio briefings / objective calls). Combat barks play
-- almost continuously in a fight, so ducking under them buried the music (65% of a mission).
local _vo_playing = false
mod:hook_safe("DialogueSystem", "update", function(self)
	local ok, playing = pcall(self.is_mission_giver_dialogue_playing, self)
	_vo_playing = ok and playing or false
end)

-- Every spoken line the game has running right now, with how near its speaker is (2026-12-12 user: "there needs to be a
-- distance check, or at least we duck it relative to your distance to the sound source"). The game keeps that list for
-- its subtitles and takes a line off when it ends. Radio and loudspeaker lines count in full; a person talking counts
-- in full close by and not at all from HEAR_M on.
local HEAR_M = 25
local STORY_CATS = { "vox_", "conversations_", "npc_", "mission_giver" }
local _subs, _subs_at = nil, -1
mod:hook_safe("DialogueSystemSubtitle", "update", function(self)
	_subs, _subs_at = self, now_unix() or 0
end)

local function is_story(dialogue)
	local cat = tostring(dialogue.category or "")
	for i = 1, #STORY_CATS do
		if cat:sub(1, #STORY_CATS[i]) == STORY_CATS[i] then return true end
	end
	return cat == "" and _last_state.music_game_state == "mission_briefing"   -- the briefing on the Valkyrie screen
end

local function nearness(dialogue, px, py, pz)
	if dialogue.is_audible == false then return 0 end
	local route, unit = dialogue.wwise_route, dialogue.currently_playing_unit
	if route == 1 or route == 21 or tostring(dialogue.category or ""):sub(1, 4) == "vox_" then return 1 end   -- radio
	if not unit then return 1 end
	if not px or not ALIVE[unit] then return 0 end
	local x, y, z = mod._xyz(unit)
	if not x then return 0 end
	local max = dialogue.subtitle_distance or HEAR_M
	local d = math.sqrt((x - px) ^ 2 + (y - py) ^ 2 + (z - pz) ^ 2)
	return math.max(0, math.min(1, (max - d) / (0.6 * max)))
end

local function story_amount()
	if not _subs or (now_unix() or 0) - _subs_at > 1 then return 0 end   -- left over from the last level
	local list = _subs:playing_localized_dialogues_array()
	if not list or #list == 0 then return 0 end
	local px, py, pz
	local player = _safe_local_player()
	if player and player.player_unit and ALIVE[player.player_unit] then px, py, pz = mod._xyz(player.player_unit) end
	local most = 0
	for i = 1, #list do
		if is_story(list[i]) then most = math.max(most, nearness(list[i], px, py, pz)) end
	end
	return most
end
mod._story_amount = story_amount

-- Voice chat: other players speaking (not your own mic).
local _speakers = {}
local _voice_listener = {}
function _voice_listener:on_participant_update(_channel, participant)
	if not participant or not participant.account_id then return end
	local me = nil
	pcall(function() local lp = Managers.player and Managers.player:local_player_safe(1); me = lp and lp:account_id() end)
	if participant.account_id == me then return end
	_speakers[participant.account_id] = participant.is_speaking and true or nil
end
pcall(function()
	Managers.event:register(_voice_listener, "chat_manager_participant_update", "on_participant_update")
end)

local _duck_sent = nil
local _duck_timer = 0
local function duck_tick(dt)
	_duck_timer = _duck_timer + dt
	if _duck_timer < 0.1 then return end
	_duck_timer = 0
	local voice = next(_speakers) ~= nil
	local amount = 0
	if mod:get("duck_dialogue") then
		local ok, a = pcall(story_amount)
		amount = _vo_playing and 1 or (ok and a or 0)
		amount = math.floor(amount * 5 + 0.5) / 5          -- steps of a fifth: walking past somebody isn't 100 events
	end
	local vo = amount > 0
	voice = voice and mod:get("duck_voice_chat") and true or false
	local key = tostring(amount) .. tostring(voice)
	if key ~= _duck_sent then
		_duck_sent = key
		emit("duck", { dialogue = vo, voice = voice, amount = amount })
	end
end
mod.duck_tick = duck_tick

local _orig_unload = mod.on_unload
mod.on_unload = function(...)
	pcall(function() Managers.event:unregister(_voice_listener, "chat_manager_participant_update") end)
	if _orig_unload then return _orig_unload(...) end
end

-- ─── Add a playlist: mod options text field → app downloads + processes it (2026-11-22) ─────────
local ADDLIST_PATH = temp_dir .. "\\conductor_addlist.txt"
mod.addlist = nil          -- { frac, text, state, name, shown_until } for the HUD bar
local _addlist_key, _addlist_timer = nil, 0

-- 2026-12-12 user: "pressing enter does not have any sort of response". Chat and the HUD bar aren't drawn while the mod
-- options are open, so every step is a pop-up, and the bar is drawn on the options page itself.
local LINK_FIELDS = { add_playlist = true, add_youtube = true }
local ANSWER_WAIT = 15     -- s without a word from the app after sending a link

local function say(text)
	mod:notify("Conductor: " .. text)
end

local function show_job(frac, text, state, name, seconds)
	local t = now_unix() or 0
	mod.addlist = { frac = frac, text = text, state = state, name = name or "",
		shown_until = state == "running" and math.huge or t + (seconds or 10) }
end

mod._link_at = nil         -- when a link was sent that the app hasn't reacted to yet

local function addlist_tick(dt)
	_addlist_timer = _addlist_timer + dt
	if _addlist_timer < 0.5 then return end
	_addlist_timer = 0
	if not _io then return end
	local f = _io.open(ADDLIST_PATH, "r")
	local line = f and f:read("*l")
	if f then f:close() end
	if not line or line == _addlist_key then
		if mod._link_at and (now_unix() or 0) - mod._link_at > ANSWER_WAIT then
			mod._link_at = nil
			show_job(0, "the music app didn't answer - try again in a moment", "error")
			say("the music app didn't answer. Try adding the playlist again in a moment.")
		end
		return
	end
	local first = _addlist_key == nil
	_addlist_key = line
	local frac, text, state, name = line:match("^([%d%.]+)|(.-)|(%a+)|(.*)$")
	if not frac then return end
	if first and state ~= "running" then return end     -- an old finished run: don't replay it
	mod._link_at = nil
	local was_running = mod._job_running
	mod._job_running = state == "running"
	show_job(tonumber(frac) or 0, text, state, name)
	if state == "running" then
		if not was_running and not mod._link_sent then say(text) end     -- a job that didn't start from the link box
		return
	end
	mod._link_sent = nil
	if state == "done" and name ~= "" then
		say(text .. ". Switching to it now.")
		refresh_playlist_options()
		mod:set("playlist", name, false)
		send_volume(true)
		if mod.watch_feedback then mod.watch_feedback(6.0) end
	else
		say(text)
	end
end
mod.addlist_tick = addlist_tick
mod.now_unix = now_unix

local function add_link(url)
	local l = url:lower()
	if not (l:find("spotify.com", 1, true) or l:find("^%s*spotify:") or l:find("youtube.com", 1, true) or l:find("youtu.be", 1, true)) then
		show_job(0, "that isn't a Spotify or YouTube Music playlist link", "error")
		say("that isn't a Spotify or YouTube Music playlist link.")
		return
	end
	if mod._link_at then say("got that one already - it's about to start."); return end
	if mod._job_running and mod.addlist and mod.addlist.state == "running" then
		say(string.format("still adding %s (%d%%). Add the next one when it's done.",
			mod.addlist.name ~= "" and mod.addlist.name or "a playlist", math.floor((mod.addlist.frac or 0) * 100)))
		return
	end
	if not app_alive() then
		show_job(0, "the music app isn't running, so nothing was added", "error")
		say("the music app isn't running, so nothing was added. Give it a few seconds to start, or type /conductor_start in chat, then try again.")
		return
	end
	emit("user", { action = "add_playlist", url = url })
	mod._link_at, mod._link_sent = now_unix() or 0, true
	show_job(0, "got the link - the download will begin shortly", "running")
	if mod.watch_feedback then mod.watch_feedback(6.0) end
	say("got it! The download will begin shortly. You can keep playing - the music switches over when it's ready.")
end

-- The bar on the mod options page, and the link boxes: emptied after Enter (DMF keeps showing the old text), with the
-- progress as their hint text while a playlist is being added.
local OVERLAY_W, OVERLAY_H = 760, 74
local _overlay = nil
local function overlay_widget()
	if _overlay then return _overlay end
	local UIWidget = require("scripts/managers/ui/ui_widget")
	_overlay = UIWidget.init("conductor_addlist_overlay", UIWidget.create_definition({
		{ pass_type = "rect", style_id = "panel", style = { vertical_alignment = "bottom", horizontal_alignment = "center",
			size = { OVERLAY_W, OVERLAY_H }, offset = { 0, -86, 90 }, color = { 235, 12, 14, 12 } } },
		{ pass_type = "text", value_id = "label", style_id = "label", value = "", style = {
			font_type = "proxima_nova_bold", font_size = 20, vertical_alignment = "bottom", horizontal_alignment = "center",
			text_vertical_alignment = "center", text_horizontal_alignment = "center",
			size = { OVERLAY_W - 30, 40 }, offset = { 0, -114, 92 }, text_color = { 255, 226, 214, 190 } } },
		{ pass_type = "rect", style_id = "back", style = { vertical_alignment = "bottom", horizontal_alignment = "center",
			size = { OVERLAY_W - 40, 10 }, offset = { 0, -100, 91 }, color = { 255, 45, 48, 45 } } },
		{ pass_type = "rect", style_id = "fill", style = { vertical_alignment = "bottom", horizontal_alignment = "center",
			size = { 0, 10 }, offset = { 0, -100, 92 }, color = { 255, 186, 160, 90 } } },
	}, "screen"))
	return _overlay
end

local function job_shown()
	local a = mod.addlist
	if a and (a.state == "running" or (now_unix() or 0) < a.shown_until) then return a end
end

mod.draw_addlist_overlay = function(ui_renderer)
	local a = job_shown()
	if not a or not ui_renderer then return end
	local w = overlay_widget()
	local full = OVERLAY_W - 40
	local bar = math.floor(full * math.max(0.01, math.min(1, a.frac or 0)))
	w.content.label = "Conductor - " .. (a.text or "")
	w.style.fill.size[1] = bar
	w.style.fill.offset[1] = math.floor((bar - full) / 2)      -- grows from the left edge
	w.style.fill.color = a.state == "error" and { 255, 200, 60, 50 } or a.state == "done" and { 255, 120, 190, 100 }
		or { 255, 186, 160, 90 }
	require("scripts/managers/ui/ui_widget").draw(w, ui_renderer)
end

mod.tidy_link_fields = function(widgets)
	local a = job_shown()
	for i = 1, #(widgets or {}) do
		local c = widgets[i].content
		local e = c and c.entry
		if e and e.mod_name == "conductor" and LINK_FIELDS[e.setting_id or ""] and not c.is_writing then
			if (mod:get(e.setting_id) or "") == "" and ((c.display_text or "") ~= "" or (c.input_text or "") ~= "") then
				c.input_text, c.display_text, c.setting_value = "", "", ""
				c._input_text, c._caret_position, c.caret_position = nil, nil, 1
				c._input_text_first_visible_pos, c.force_caret_update = 1, true
			end
			c._conductor_hint = c._conductor_hint or c.placeholder_text
			c.placeholder_text = a and a.state == "running" and
				string.format("%d%% - %s", math.floor((a.frac or 0) * 100), a.text or "") or c._conductor_hint
		end
	end
end

if not mod._soft_reloading then
	local told = false
	local function safe(fn, ...)
		local ok, err = pcall(fn, ...)
		if not ok and not told then told = true; mod:info("[Conductor] options page bar: %s", tostring(err)) end
	end
	mod:hook_safe("DMFOptionsView", "_draw_widgets", function(self, dt, t, input_service, ui_renderer)
		safe(mod.draw_addlist_overlay, ui_renderer)
	end)
	mod:hook_safe("DMFOptionsView", "update", function(self)
		safe(mod.tidy_link_fields, self._settings_content_widgets)
	end)
end

mod.viz_io = _io
mod.viz_path = temp_dir .. "\\conductor_viz.txt"
pcall(function()
	if mod._soft_reloading then return end   -- already registered; re-registering would inject a second copy
	mod:register_hud_element({
		class_name = "HudElementConductorViz",
		filename = "conductor/scripts/mods/conductor/HudElementConductorViz",
		use_hud_scale = true,
		visibility_groups = { "alive", "dead", "tactical_overlay" },
	})
end)

pcall(function()
	if mod._soft_reloading then return end   -- already registered; re-registering would inject a second copy
	mod:register_hud_element({
		class_name = "HudElementConductorProgress",
		filename = "conductor/scripts/mods/conductor/HudElementConductorProgress",
		use_hud_scale = true,
		visibility_groups = { "alive", "dead", "tactical_overlay", "communication_wheel" },
	})
end)

mod.on_setting_changed = function(setting_id)
	if setting_id == "add_playlist" or setting_id == "add_youtube" then
		local url = mod:get(setting_id)
		if type(url) == "string" and url:match("%S") then
			add_link(url)
			mod:set(setting_id, "", false)
		end
		return
	end
	if (setting_id == "playlist" or setting_id == "direction") and mod.watch_feedback then mod.watch_feedback(4.0) end
	send_volume(true)
	apply_mute()
end

mod.on_disabled = function()
	-- 2026-12-07 user: disabled in mod options -> no music at all. Always hand the music slider back
	-- (don't trust the cached mute flag) and tell the app to go quiet and stop directing.
	send_volume(true)
	_muted = false
	local v = _music_param or user_sound("options_music_slider", 100)
	local ok, err = pcall(Wwise.set_parameter, "options_music_slider", v)
	mod:info("[Conductor] disabled - game music slider restored to %s (%s)", tostring(v), ok and "ok" or tostring(err))
end

mod:command("conductor_start", "Start the Conductor music app", function()
	_launched_at = now_unix()
	if launch_app() then mod:echo("[Conductor] Starting the music app...") end
end)

mod.check_dev_commands = check_dev_commands

mod:command("conductor_snapshot", "Re-send current music state to the Conductor app", function()
	resend_snapshot()
	mod:echo("[Conductor] snapshot sent → " .. OUT_PATH)
end)

open_output()
