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
		user    {action="downvote"}                    — player pressed the downvote key
		user    {action="undownvote", id="<8 hex>"}    — player clicked X on a downvoted song in the options page
		volume  {..., hud=true|false}                  — the HUD switch (the app does no HUD work while it is off)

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
-- DMF reads allow_rehooking from the mod's data, not from new_mod's options (conductor.mod), so the soft "reload" never
-- replaced a hook: the old ones kept writing game states into the old event file. Set it here, first.
pcall(function() getmetatable(mod._data).__index.allow_rehooking = true end)   -- as DMF's own set_internal_data does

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
	if t then parts[#parts + 1] = '"t":' .. string.format("%.2f", t) end   -- %.4g rounded the clock to 1 s after 17 min of uptime, 10 s after 2 h 47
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

-- 2026-12-16: my own blows, as they land. The user marks "hit here" on their big hits, kills of specials / monsters
-- and blasts; kills_5s (every 0.5 s) could not show those. Blows are summed over 0.1 s and sent as one "strike":
-- dmg (all), max (the biggest one), n, kills, weak (weak-spot hits), crit, top (kind of the enemy hit hardest).
local _strike = { n = 0, dmg = 0, max = 0, kills = 0, weak = 0, crit = 0, top = nil, breed = nil, t = 0 }
local function _note_strike(attacked, weak, dmg, result, crit)
	local s = _strike
	dmg = tonumber(dmg) or 0
	s.n, s.dmg = s.n + 1, s.dmg + dmg
	if result == "died" then
		s.kills = s.kills + 1
		-- 2026-12-17 user: record kills verbosely. Every kill of mine, as it happens, with what it was. What matters for
		-- the music is the importance of the enemy (a special after a run of lesser ones), never the damage.
		local kind, name = "other", nil
		if attacked then kind, name = _breed_of(attacked) end
		emit("game", { event = "kill", kind = kind, breed = name, weak = weak and true or nil, crit = crit and true or nil })
	end
	if weak then s.weak = s.weak + 1 end
	if crit then s.crit = s.crit + 1 end
	if dmg >= s.max or s.top == nil then
		s.max = math.max(s.max, dmg)
		if attacked then s.top, s.breed = _breed_of(attacked) end
	end
end
mod.strike_tick = function(dt)
	local s = _strike
	s.t = s.t + dt
	if s.n == 0 or s.t < 0.1 then return end
	emit("game", { event = "strike", dmg = math.floor(s.dmg + 0.5), max = math.floor(s.max + 0.5), n = s.n, kills = s.kills,
		weak = s.weak, crit = s.crit, kind = s.top, breed = s.breed })
	s.n, s.dmg, s.max, s.kills, s.weak, s.crit, s.top, s.breed, s.t = 0, 0, 0, 0, 0, 0, nil, nil, 0
end

pcall(function()
	mod:hook_safe("AttackReportManager", "add_attack_result", function(_self, _dp, attacked, attacking_unit, _dir, _pos, weak, dmg, attack_result, _type, _eff, crit)
		local me = _safe_local_player()
		if not (me and attacking_unit == me.player_unit) then return end
		if attack_result == "died" then _note_kill(game_time() or 0) end
		pcall(_note_strike, attacked, weak, dmg, attack_result, crit)
	end)
	mod:hook_safe("AttackReportManager", "rpc_add_attack_result", function(_self, _ch, _dp, attacked_id, _alu, _b, _dir, _pos, weak, dmg, attack_result_id, _type, _eff, crit)
		local res = NetworkLookup and NetworkLookup.attack_results and NetworkLookup.attack_results[attack_result_id]
		if res == "died" then _note_kill(game_time() or 0) end     -- reports sent to me are my own attacks
		pcall(function()
			local unit = attacked_id and Managers.state.unit_spawner and Managers.state.unit_spawner:unit(attacked_id)
			_note_strike(unit, weak, dmg, res, crit)
		end)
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
	local notable = {}                                   -- specials / elites / monsters seen alive: { unit, kind, breed, group }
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
			notable = {}
		end
		last_now = now
		-- 2026-12-17: a special / elite / monster going down near me, whoever killed it ("enemy_down"). dead = its body is
		-- still there (killed); otherwise it is gone (killed and cleared, or despawned): told apart by `dead`.
		pcall(function()
			for i = #notable, 1, -1 do
				local e = notable[i]
				local here = ALIVE[e[1]]
				if not (here and (HEALTH_ALIVE == nil or HEALTH_ALIVE[e[1]])) then
					local g = e[4]
					local d = g and math.sqrt((g.x - px) ^ 2 + (g.y - py) ^ 2 + (g.z - pz) ^ 2) or nil
					if d == nil or d <= 40 then
						emit("game", { event = "enemy_down", kind = e[2], breed = e[3], dist = d and math.floor(d) or nil, dead = here and true or false })
					end
					table.remove(notable, i)
				end
			end
		end)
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
						if b[1] == "special" or b[1] == "elite" or b[1] == "monster" then
							notable[#notable + 1] = { u, b[1], b[2], g }
						end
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
				-- the music reacts only to what is close to the player. enemy_near is sent once, where the enemy spawns
				-- (mostly 15-60 m, often behind walls); this one is sent when a special / elite group gets close.
				if not g.close and d <= 15 and (g.kind == "special" or g.kind == "elite") then
					g.close = true
					local b = breed[g.leader]
					emit("game", { event = "enemy_close", kind = g.kind, breed = b and b[2] or nil, dist = math.floor(d), n = g.n })
				end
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
				-- 2026-12-18 user: enemies are tracked in 3 dimensions - height (z) rides along as the 6th field
				s[i] = string.format("%d,%d,%d,%d,%s,%d", math.floor(g.x), math.floor(g.y), g.n, math.floor(g.eta), string.sub(g.kind or "o", 1, 1), math.floor(g.z))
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

-- >>> B6 zones v1
-- 2026-12-19 (plan B6): airlocks, checkpoints and the mission-start zone, recorded only (nothing here acts on them).
-- OFF unless the mod setting "tele_zones" is true (dev command "zones on" / "zones off"; kept across restarts).
-- Off: nothing is hooked, no engine call is made, no line is written.
-- How the game knows them (its own level data, read on this client):
--   gate   a Trigger volume whose condition is "all_players_inside_no_enemies": the room the squad must all stand in
--          before the game seals it (airlocks, lifts). kind "airlock" when an Airlock unit is within 30 m of it.
--   start  a SafeVolume: the spawn area the director holds spawns in until someone leaves it.
--   door   a door changing state within 30 m of me (DoorExtension, server and client).
--   location  the area name the HUD shows on entering a new area.
-- Cost: the level's trigger list is read once, 40 a tick; after that a few distance sums each 0.5 s and a volume test
-- only for gates within 50 m. Three ticks over 4 ms close together, or more than one every 5 min for a while (a slow
-- one is forgotten after 600 quick ones), and it switches itself off until the next level.
do
	local NEAR, AIR_R, DOOR_R, DOOR_NEAR, NEAR_R = 50, 30, 15, 30, 8      -- metres
	local SCAN, BUDGET_MS, DEFS = 40, 4, 12
	local GATE_COND, VOL = "all_players_inside_no_enemies", "c_volume"
	local Z = { on = mod:get("tele_zones") == true }
	local door_last = setmetatable({}, { __mode = "k" })
	local door_win, door_n = 0, 0

	local function lxyz(u)                                   -- a level unit's position as numbers (nil if gone)
		if not u or not Unit.alive(u) then return nil end
		local v = Unit.world_position(u, 1)
		if not v then return nil end
		return v.x, v.y, v.z
	end
	local function clear_params(zones)
		_pending_param.airlock, _pending_param.safe_zone, _pending_param.zones = 0, 0, zones
	end
	local function new_level(cs)
		Z.cs, Z.gates, Z.safes, Z.airs, Z.seen = cs, {}, {}, {}, setmetatable({}, { __mode = "k" })
		Z.trig_i, Z.trig_n, Z.small, Z.scanned, Z.told = 0, -1, false, false, -1
		Z.cur, Z.all, Z.sealed, Z.miss, Z.since = nil, false, false, 0, nil
		Z.safe, Z.safe_done, Z.loc, Z.bad, Z.dead, Z.shut = false, false, nil, 0, false, nil
		door_last = setmetatable({}, { __mode = "k" })
		clear_params(-1)
	end
	local function add_gate(u, how, force)
		local x, y, z = lxyz(u)
		if not x then return end
		local kind, best = "gate", nil
		for i = 1, #Z.airs do
			local a = Z.airs[i]
			local d = math.sqrt((a[1] - x) ^ 2 + (a[2] - y) ^ 2 + (a[3] - z) ^ 2)
			if d <= AIR_R and (best == nil or d < best) then best, kind = d, "airlock"; a.used = true end
		end
		Z.gates[#Z.gates + 1] = { id = #Z.gates + 1, unit = u, x = x, y = y, z = z, kind = force or kind, how = how, air = best }
	end
	local function scan(cs)
		if not Z.small then                                  -- the short lists, at once
			Z.small = true
			local al = cs:get_units_from_component_name("Airlock")
			for i = 1, #al do
				local x, y, z = lxyz(al[i])
				if x then Z.airs[#Z.airs + 1] = { x, y, z, unit = al[i] } end
			end
			local sl = cs:get_units_from_component_name("SafeVolume")
			for i = 1, #sl do
				local x, y, z = lxyz(sl[i])
				if x and Unit.has_volume(sl[i], VOL) then Z.safes[#Z.safes + 1] = { unit = sl[i], x = x, y = y, z = z } end
			end
		end
		local list = cs:get_units_from_component_name("Trigger")
		local n = #list
		local stop = math.min(n, Z.trig_i + SCAN)
		for i = Z.trig_i + 1, stop do
			local u = list[i]
			if u and not Z.seen[u] then
				Z.seen[u] = true
				if Unit.alive(u) then
					local comps = cs:get_components(u, "Trigger")
					local c = comps and comps[1]
					if c and c:get_data(u, "trigger_condition") == GATE_COND then
						add_gate(u, Unit.has_volume(u, VOL) and "volume" or "near")   -- never test a volume the unit lacks
					end
				end
			end
		end
		Z.trig_i = stop
		if stop < n then return end
		Z.scanned, Z.trig_n = true, n
		for i = 1, #Z.airs do                                -- an Airlock unit with no gate volume near it: by distance
			local a = Z.airs[i]
			if not a.used and not a.gate then a.gate = true; add_gate(a.unit, "near", "airlock") end
		end
		if #Z.gates ~= Z.told then
			Z.told = #Z.gates
			emit("game", { event = "zone_scan", triggers = n, gates = #Z.gates, airlocks = #Z.airs, safe = #Z.safes })
			for i = 1, math.min(#Z.gates, DEFS) do
				local g = Z.gates[i]
				emit("game", { event = "zone_def", id = g.id, kind = g.kind, how = g.how, x = math.floor(g.x), y = math.floor(g.y), z = math.floor(g.z),
					air = g.air and math.floor(g.air) or nil })
			end
		end
		_pending_param.zones = #Z.gates
	end
	local function inside(g, pos, x, y, z)
		if g.how == "near" then
			return (g.x - x) ^ 2 + (g.y - y) ^ 2 + (g.z - z) ^ 2 <= NEAR_R * NEAR_R
		end
		return Unit.alive(g.unit) and Unit.is_point_inside_volume(g.unit, VOL, pos) and true or false
	end
	local function level_param()
		_pending_param.airlock = Z.cur == nil and 0 or (Z.sealed and 3 or (Z.all and 2 or 1))
	end
	local function leave(now, why)
		local g = Z.cur
		if not g then return end
		emit("game", { event = "airlock", what = "out", id = g.id, kind = g.kind, why = why, dur = Z.since and math.floor(now - Z.since) or nil })
		Z.cur, Z.all, Z.sealed, Z.miss, Z.since = nil, false, false, 0, nil
		level_param()
	end
	local function tick()
		if not Z.on then return end
		local now = game_time()
		local em = Managers.state and Managers.state.extension
		local cs = em and em:system("component_system")
		if not now or not cs then return end
		if cs ~= Z.cs then leave(now, "level"); new_level(cs) end
		if Z.dead then return end
		local c0 = _os and _os.clock and _os.clock()
		if not Z.scanned or #cs:get_units_from_component_name("Trigger") ~= Z.trig_n then
			if Z.scanned then Z.scanned, Z.trig_i = false, 0 end   -- levels loaded later: read the list again (known units are skipped)
			scan(cs)
		end
		local me = _safe_local_player()
		local unit = me and me.player_unit
		if not unit or not ALIVE[unit] then                    -- dead / not spawned: nowhere
			leave(now, "gone")
			if Z.safe then Z.safe = false; emit("game", { event = "safe", on = false, why = "gone" }); _pending_param.safe_zone = 0 end
			return
		end
		local px, py, pz = mod._xyz(unit)
		if not px then return end
		local pos = Unit.world_position(unit, 1) + Vector3.up() * 0.25
		-- gates
		local g = Z.cur
		if g and not inside(g, pos, px, py, pz) then g = nil end
		if not g then
			for i = 1, #Z.gates do
				local h = Z.gates[i]
				if (h.x - px) ^ 2 + (h.y - py) ^ 2 + (h.z - pz) ^ 2 <= NEAR * NEAR and inside(h, pos, px, py, pz) then g = h; break end
			end
		end
		if g ~= Z.cur then
			if g == nil then
				Z.miss = Z.miss + 1
				if Z.miss >= 2 then leave(now, "left") end       -- two ticks outside: not a step over the edge
			else
				leave(now, "moved")
				Z.cur, Z.since, Z.miss = g, now, 0
				emit("game", { event = "airlock", what = "in", id = g.id, kind = g.kind, how = g.how })
				local c = Z.shut                                 -- a door that shut within 3 s, right here: it shut behind me
				if c and now - c[1] <= 3 and now >= c[1] and (g.x - c[2]) ^ 2 + (g.y - c[3]) ^ 2 + (g.z - c[4]) ^ 2 <= DOOR_R * DOOR_R then
					Z.sealed = true
					emit("game", { event = "airlock", what = "sealed", id = g.id, kind = g.kind })
				end
			end
		else
			Z.miss = 0
		end
		g = Z.cur
		if g and Z.miss == 0 then                              -- is everyone in? (the game's own condition, less its enemy check)
			local n_in, n = 0, 0
			for _, p in pairs(Managers.player:players()) do
				local u = p.player_unit
				if u and ALIVE[u] then
					n = n + 1
					if u == unit then
						n_in = n_in + 1
					else
						local ax, ay, az = mod._xyz(u)
						if ax and inside(g, Unit.world_position(u, 1) + Vector3.up() * 0.25, ax, ay, az) then n_in = n_in + 1 end
					end
				end
			end
			local all = n > 0 and n_in == n
			if all and not Z.all then emit("game", { event = "airlock", what = "all", id = g.id, kind = g.kind, n = n }) end
			Z.all = all
		end
		level_param()
		-- the start zone: until I first step out of it
		if not Z.safe_done and #Z.safes > 0 then
			local s_in = false
			for i = 1, #Z.safes do
				local s = Z.safes[i]
				if Unit.alive(s.unit) and Unit.is_point_inside_volume(s.unit, VOL, pos) then s_in = true; break end
			end
			if s_in ~= Z.safe then
				Z.safe = s_in
				emit("game", { event = "safe", on = s_in })
				if not s_in then Z.safe_done = true end
			end
		end
		_pending_param.safe_zone = Z.safe and 1 or 0
		if c0 then
			if (_os.clock() - c0) * 1000 > BUDGET_MS then
				Z.bad = Z.bad + 1
				if Z.bad > 2.5 then
					Z.dead = true
					leave(now, "budget")
					clear_params(-1)
					emit("tele_err", { where = "zones", err = "over " .. BUDGET_MS .. " ms three times: off until the next level" })
				end
			elseif Z.bad > 0 then
				Z.bad = math.max(0, Z.bad - 1 / 600)               -- a rare hitch from somewhere else is let go, not kept for the whole level
			end
		end
	end
	local hooks
	mod._zone_tick = function() guard("zones", tick) end
	mod._zones_set = function(on)
		Z.on = on and true or false
		mod:set("tele_zones", Z.on, false)
		if Z.on then
			hooks()
		else
			local now = game_time() or 0
			leave(now, "off")
			Z.cs = nil                                         -- read the level again when switched back on
			clear_params(-1)
		end
	end

	local function hook_doors()
		mod:hook_safe("DoorExtension", "_set_current_state", function(self, state)
			if not Z.on or Z.dead or not Z.cs then return end
			local u = self._unit
			if not u or door_last[u] == state then return end
			door_last[u] = state
			local me = _safe_local_player()
			local pu = me and me.player_unit
			if not pu or not ALIVE[pu] then return end
			local px, py, pz = mod._xyz(pu)
			local dx, dy, dz = lxyz(u)
			if not px or not dx then return end
			local d = math.sqrt((dx - px) ^ 2 + (dy - py) ^ 2 + (dz - pz) ^ 2)
			if d > DOOR_NEAR then return end
			local g = Z.cur
			local at = g and (g.x - dx) ^ 2 + (g.y - dy) ^ 2 + (g.z - dz) ^ 2 <= DOOR_R * DOOR_R
			local t = game_time() or 0
			if state == "closed" then Z.shut = { t, dx, dy, dz } end
			if t < door_win or t - door_win >= 10 then door_win, door_n = t, 0 end
			if door_n < 12 then                                -- never more than 12 door lines in 10 s
				door_n = door_n + 1
				emit("game", { event = "door", state = tostring(state), dist = math.floor(d), gate = at and g.id or nil })
			end
			if at then
				local closed = state == "closed"
				if closed and not Z.sealed then
					Z.sealed = true
					emit("game", { event = "airlock", what = "sealed", id = g.id, kind = g.kind })
				elseif not closed and Z.sealed then
					Z.sealed = false
					emit("game", { event = "airlock", what = "open", id = g.id, kind = g.kind })
				end
				level_param()
			end
		end)
	end
	local function hook_location()
		mod:hook_safe("HudElementAreaNotificationPopup", "event_player_set_new_location", function(self, player, full_text, short_text)
			if not Z.on then return end
			if self._player and self._player ~= player then return end
			local name = tostring(full_text or short_text or "")
			if name ~= "" and name ~= Z.loc then
				Z.loc = name
				emit("game", { event = "location", name = name })
			end
		end)
	end
	hooks = function()                                     -- hooked only once zone telemetry is on: off, the mod hooks nothing new
		if Z.hooked then return end
		Z.hooked = true
		pcall(hook_doors)
		pcall(hook_location)
	end
	if Z.on then hooks() end
end
-- <<< B6 zones v1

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
	if mod.strike_tick then pcall(mod.strike_tick, dt) end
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
	if mod._zone_tick then pcall(mod._zone_tick) end     -- B6: airlocks / checkpoints (off unless tele_zones is set)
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

-- ─── Status file from the app ────────────────────────────────────────────────
-- line 1 = title, line 2 = "dv <stamp>" (downvote list) or "idle", line 3 = heartbeat, line 4 = "<id>|<text>", line 5 = victory flag.
local STATUS_PATH = temp_dir .. "\\conductor_status.txt"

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
			mod:echo("%s", "[Conductor] " .. text)       -- "%s": echo runs string.format, a song title may contain %
			local ok_v, open_ = pcall(function() return Managers.ui:view_active("dmf_options_view") end)
			local page = ok_v and open_ and true or false
			if page then mod:notify("%s", "Conductor: " .. text) end   -- chat is not drawn over the options page
			if mod._link_at and text:find("^Already") then     -- a link was refused: say so where it can be seen
				mod._link_at, mod._link_sent, mod.addlist = nil, nil, nil
				if not page then mod:notify("%s", "Conductor: " .. text) end
			end
		end
		_feedback_watch = 0
	end
end

mod.watch_feedback = function(seconds, show_current)
	if _feedback_seen == nil then
		if show_current then _feedback_seen = -1 else check_feedback() end   -- show_current: the message there now is for us
	end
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
			mod:echo("%s", "[Conductor] " .. text)
		end
		if id and id > newest then newest = id end
	end
	f:close()
	_feed_seen = newest
end

mod.feed_tick = feed_tick

local _feedback_poll = 0
mod.feedback_tick = function(dt)
	if _feedback_watch > 0 then
		_feedback_watch = _feedback_watch - dt
		_feedback_poll = _feedback_poll + dt
		if _feedback_poll >= 0.1 then          -- 10 reads a second, not one per frame
			_feedback_poll = 0
			check_feedback()
		end
	end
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
--   downvote   same as pressing the downvote keybind
--   snapshot   re-send all current music states
--   zones on / zones off   airlock / checkpoint telemetry (block "B6 zones"; saved as the setting tele_zones)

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
	elseif cmd == "downvote" then
		if mod.downvote_song then mod.downvote_song() end
		emit("dev", { cmd = cmd, ok = true })
	elseif cmd == "snapshot" then
		resend_snapshot()
		emit("dev", { cmd = cmd, ok = true })
	elseif cmd == "zones on" or cmd == "zones off" then
		local on = (cmd == "zones on")
		if mod._zones_set then mod._zones_set(on) end
		emit("dev", { cmd = cmd, ok = mod._zones_set ~= nil, zones = on })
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

local _victory_through = false   -- status line 5: the app's net plays the mission end (victory + results screen)

local function app_alive()
	if not _io then return false end
	local f = _io.open(STATUS_PATH, "r")
	if not f then _victory_through = false; return false end
	f:read("*l")
	local l2 = f:read("*l") or ""
	local was_idle = mod._app_idle
	mod._app_idle = l2 == "idle"
	-- 2026-12-20: "idle" = Conductor is out (no supported graphics card, or the net is restarting): show why in chat
	-- (seen idle late, after a (re)load: the message already there is shown, not taken as old)
	if mod._app_idle and not was_idle and mod.watch_feedback then mod.watch_feedback(15.0, true) end
	mod._dv_stamp = l2:match("^dv (%d+)$") or mod._dv_stamp      -- the downvote list's stamp: a change = re-read the list
	local beat = tonumber(f:read("*l") or "")
	f:read("*l")
	_victory_through = (f:read("*l") or "") == "victory_through=1"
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
local _app_timer = 1          -- the first tick looks at once: the game's music is held off from the start
local _launched_at = nil
-- 2026-12-22 user: no blast at start-up. The game's music slider is up for Conductor's sake, so while the app is still
-- starting the game's own music stays off too - for BOOT_HOLD_S at most, so a failed start never means silence.
local BOOT_HOLD_S = 30
local _boot_until = (now_unix() or 0) + BOOT_HOLD_S
local function starting()
	if _alive then _boot_until = 0 end
	return mod:get("auto_start") and _shell32 ~= nil and (now_unix() or math.huge) < _boot_until
end

-- 2026-12-08: cutscenes play the game's own score - Conductor steps aside (the app fades out on the same states).
-- mission_briefing is the Valkyrie LOADING screen, not a cutscene: Conductor keeps playing there (user 2026-12-12).
-- 2026-12-18 user: the mission intro (players walking in, mission_intro) is NOT a cutscene either: Conductor plays over it.
local CUTSCENE_STATES = { cinematic = true, cinematic_pot = true, victory = true, defeat = true }
local _cutscene = false
local function in_cutscene()
	local gs = _last_state.music_game_state
	-- the app says its net (trained on mission ends) plays victory + results: keep the game's music off there
	if _victory_through and _alive and gs == "victory" then return false end
	if CUTSCENE_STATES[gs or ""] then return true end
	if gs == "mission_briefing" or gs == "mission_intro" then return false end   -- whatever the cinematic manager says
	local cm = Managers and Managers.state and Managers.state.cinematic
	if cm and cm.is_playing then
		local ok, playing = pcall(cm.is_playing, cm)
		if ok and playing then return true end
	end
	return false
end

local function should_mute()
	return mod:is_enabled() and mod:get("mute_game_music") and (_alive and not mod._app_idle or starting()) and not _cutscene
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
		level   = mod:get("level") or 80,
		enabled = mod:is_enabled() and true or false,
		playlist = mod:get("playlist"),
		direction = mod:get("direction") or "conductor",
		hud = mod:get("show_hud") == true,
		redo = mod:get("redo_songs") == true,
	}
	local key = string.format("%s|%s|%s|%s|%s|%s|%s|%s", v.master, v.music, v.level, tostring(v.enabled),
		tostring(v.playlist), tostring(v.direction), tostring(v.hud), tostring(v.redo))
	if force or key ~= _last_volume then
		_last_volume = key
		emit("volume", v)
	end
end

-- ─── Downvote: the only song feedback (2026-12-19) ─────────────────────────────────────────────────────────────
-- The key tells the app; the app excludes the song from that playlist, leaves it with a blend and says so (status line 4 ->
-- chat). The list in the options page is built from %TEMP%\conductor_downvotes.txt (see conductor_data.lua); an X sends
-- "undownvote". Defined at every script load, not only on a rebuild: at first game start no rebuild runs.
local DATA_FILE = "conductor/scripts/mods/conductor/conductor_data"
local LOC_FILE = "conductor/scripts/mods/conductor/conductor_localization"

local function app_running()
	return _alive and not mod._app_idle
end

mod.downvote_song = function()
	if not mod:is_enabled() then return end
	local title
	local f = _io and _io.open(STATUS_PATH, "r")
	if f then title = f:read("*l"); f:close() end
	if not app_running() or not title or title == "" then
		mod:echo("%s", "[Conductor] Nothing is playing, so there is nothing to downvote.")
		return
	end
	emit("user", { action = "downvote" })
	if mod.watch_feedback then mod.watch_feedback(4.0) end
end

-- the clicked row goes at once: hide its template and make the open options page redraw
local function hide_row(id)
	local ui = Managers and Managers.ui
	local view = ui and ui:view_instance("dmf_options_view")
	local sets = view and view._options_templates and view._options_templates.dynamic_widget_sets
	local set = sets and sets[mod:get_name()]
	if not set or not set.templates then return end
	for index, t in pairs(set.templates) do
		if t.setting_id == "dv_song_" .. id then
			t.hidden = true
			set.templates[index] = nil
			view._dynamic_options_changed_entry = t
			return
		end
	end
end

local function undownvote(id)
	if not app_running() then
		mod:notify("%s", "Conductor: the music app isn't running, so nothing was changed.")
		return
	end
	emit("user", { action = "undownvote", id = id })
	if mod.watch_feedback then mod.watch_feedback(4.0) end
	pcall(hide_row, id)
end

local function define_undownvote_functions()
	for _, name in ipairs(mod._dv_fns or {}) do mod[name] = nil end       -- stale ones from a previous list
	mod._dv_fns = {}
	for _, r in ipairs(mod._dv_rows or {}) do
		local name = "undownvote_" .. r.id
		local id = r.id
		mod[name] = function() undownvote(id) end
		mod._dv_fns[#mod._dv_fns + 1] = name
	end
end
define_undownvote_functions()

-- Re-build the options page's data from the two option files (DMF builds the page from what it was given at game start;
-- a new array put in this mod's slot is what the page reads the next time it opens).
mod.rebuild_options = function()
	local dmf = get_mod("DMF")
	if not (dmf and dmf.initialize_mod_options and dmf.initialize_mod_localization and mod.io_dofile) then return false end
	local ok, err = pcall(function()
		local loc = mod:io_dofile(LOC_FILE)
		local warning = mod.warning
		mod.warning = function() end                           -- initialize_mod_localization warns when called again
		local ok_l, err_l = pcall(dmf.initialize_mod_localization, mod, loc)
		mod.warning = warning
		if not ok_l then error(err_l) end
		local data = mod:io_dofile(DATA_FILE)                  -- also refreshes mod._dv_rows / mod._dv_text
		local all = dmf.options_widgets_data
		local before = #all
		dmf.initialize_mod_options(mod, data.options)
		local fresh = table.remove(all)                        -- the appended array: move it to this mod's slot
		for i = 1, before do
			local a = all[i]
			if a and a[1] and a[1].mod_name == mod:get_name() then all[i] = fresh; fresh = nil; break end
		end
		if fresh then all[#all + 1] = fresh end
	end)
	if ok then
		define_undownvote_functions()
	elseif not mod._rebuild_told then
		mod._rebuild_told = true
		mod:info("[Conductor] options page rebuild failed: %s", tostring(err))
		mod:echo("%s", "[Conductor] The downvoted-songs list will update after a game restart.")
	end
	return ok
end

-- the app changed its list (status line 2 stamp): rebuild only when the file really differs from what the page was built with
mod.check_downvote_list = function()
	local f = _io and _io.open(temp_dir .. "\\conductor_downvotes.txt", "r")
	local text = ""
	if f then text = f:read("*a") or ""; f:close() end
	if text ~= (mod._dv_text or "") then mod.rebuild_options() end
end

-- one-off clean-up (safe to repeat): the six old rating keys would print "function not found" on every press, and the two
-- saved HUD checkboxes are replaced by show_hud
pcall(function()
	local dmf = get_mod("DMF")
	for _, id in ipairs({ "thumbs_up", "thumbs_down", "change_up", "change_down", "timing_up", "timing_down" }) do
		if dmf and dmf.add_mod_keybind then pcall(dmf.add_mod_keybind, mod, id, {}) end
		mod:set(id, nil)
		mod[id] = nil
	end
	mod:set("ai_strip", nil)
	mod:set("visualiser", nil)
end)

mod:command("conductor_downvote", "Downvote the song that is playing", function() mod.downvote_song() end)

local function app_tick(dt)
	_app_timer = _app_timer + dt
	if _app_timer < 1 then return end
	_app_timer = 0
	_alive = app_alive()
	if _alive and mod._dv_stamp and mod._dv_stamp ~= mod._dv_seen_stamp then
		mod._dv_seen_stamp = mod._dv_stamp
		if mod.check_downvote_list then pcall(mod.check_downvote_list) end
	end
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
local _bg_muted = mod._bg_muted_kept or false      -- kept over a soft reload: forgotten, the un-mute was never sent
mod:hook_safe("Wwise", "set_state", function(group, state)
	if group == "options_mute_all" then
		local muted = (state == "true")
		if muted ~= _bg_muted then
			_bg_muted = muted
			mod._bg_muted_kept = muted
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

local _duck_src = nil
local function story_amount()
	_duck_src = nil
	if not _subs or (now_unix() or 0) - _subs_at > 1 then return nil end  -- no subtitle list (left over from the last level)
	local list = _subs:playing_localized_dialogues_array()
	if not list or #list == 0 then return 0 end
	local px, py, pz
	local player = _safe_local_player()
	if player and player.player_unit and ALIVE[player.player_unit] then px, py, pz = mod._xyz(player.player_unit) end
	local most = 0
	for i = 1, #list do
		if is_story(list[i]) then
			local n = nearness(list[i], px, py, pz)
			if n > most then
				most = n
				_duck_src = tostring(list[i].category or "") .. ":" .. tostring(list[i].speaker_name or list[i].currently_playing_unit and "unit" or "radio")
			end
		end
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
		-- The mission-giver flag forced a full duck for any such line, wherever its speaker was (hub NPCs across the room).
		-- Now the subtitle list (with distance) decides; the flag only counts when there is no list to go by.
		local ok, a = pcall(story_amount)
		if ok and a ~= nil then amount = a else amount = _vo_playing and 1 or 0 end
		amount = math.floor(amount * 5 + 0.5) / 5          -- steps of a fifth: walking past somebody isn't 100 events
	end
	local vo = amount > 0
	voice = voice and mod:get("duck_voice_chat") and true or false
	local key = tostring(amount) .. tostring(voice)
	if key ~= _duck_sent then
		_duck_sent = key
		emit("duck", { dialogue = vo, voice = voice, amount = amount, src = vo and _duck_src or nil })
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
	if mod.draw_logo then mod.draw_logo(ui_renderer) end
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
	mod._logo_on = mod.logo_shown and mod.logo_shown(widgets) or false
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

-- >>> logo v1 (2026-12-23): the Conductor mark (an organ front) at the top right of the mod options page, only while this
-- mod's own settings are shown. Drawn from plain rectangles: x, y, width, height, colour (1 = bone, 2 = orange), so it
-- needs no picture file and no other mod.
do
local LOGO = {
	47.5,0,0.625,1,1, 47.125,1,1.375,1,1, 46.625,2,2.375,1,1, 46.25,3,3.125,1,1, 45.75,4,4.125,1,1,
	45.375,5,4.875,1,1, 45.125,6,5.375,1,1, 45.5,7,4.625,1,1, 46,8,3.625,1,1, 46.375,9,2.875,1,1, 46.875,10,1.875,1,1,
	47,11,1.625,1,1, 46.5,12,2.625,1,1, 46,13,3.625,1,1, 45.625,14,4.375,1,1, 45.125,15,5.375,1,1,
	44.625,16,6.375,1,1, 44.25,17,7.125,1,1, 43.75,18,8.125,1,1, 43.25,19,4.375,1,1, 48,19,4.375,1,1,
	42.875,20,4.125,1,1, 48.625,20,4.125,1,1, 42.375,21,4,1,1, 49.25,21,4,1,1, 41.875,22,3.875,1,1,
	47.625,22,0.375,1,1, 49.875,22,3.875,1,1, 41.5,23,3.625,1,1, 47,23,1.625,1,1, 50.5,23,3.625,1,1,
	51.125,24,3.5,1,1, 46.25,24,3.125,1,1, 41,24,3.5,1,1, 45.5,25,4.625,1,1, 51.625,25,3.5,1,1, 40.5,25,3.5,1,1,
	52.25,26,3.25,1,1, 44.875,26,5.875,1,1, 40.125,26,3.25,1,1, 44.125,27,7.375,1,1, 52.875,27,3.125,1,1,
	39.625,27,3.125,1,1, 39.125,28,3,1,1, 43.375,28,8.875,1,1, 53.5,28,3,1,1, 42.75,29,10.125,1,1, 54.125,29,2.75,1,1,
	38.75,29,2.75,1,1, 54.75,30,2.625,1,1, 38.25,30,2.625,1,1, 42,30,11.625,1,1, 55.25,31,2.625,1,1,
	37.75,31,2.625,1,1, 81.25,31,0.375,1,1, 14,31,0.375,1,1, 41.25,31,13.125,1,1, 40.5,32,14.625,1,1,
	13.5,32,1.375,1,1, 37.625,32,2.125,1,1, 55.875,32,2.125,1,1, 80.75,32,1.375,1,1, 80.375,33,2.125,1,1,
	56.5,33,1.5,1,1, 13.125,33,2.125,1,1, 39.875,33,15.875,1,1, 37.625,33,1.5,1,1, 57.125,34,0.875,1,1,
	12.625,34,3.125,1,1, 37.625,34,0.875,1,1, 79.875,34,3.125,1,1, 39.125,34,8.125,1,1, 48.375,34,8.125,1,1,
	38.875,35,7.5,1,1, 79.5,35,3.875,1,1, 49.25,35,7.5,1,1, 12.25,35,3.875,1,1, 11.75,36,4.875,1,1,
	38.875,36,6.625,1,1, 50.125,36,6.625,1,1, 79,36,4.875,1,1, 78.625,37,5.625,1,1, 11.375,37,5.625,1,1,
	51,37,5.75,1,1, 38.875,37,5.75,1,1, 11.75,38,4.875,1,1, 79,38,4.875,1,1, 38.875,38,4.75,1,1, 52,38,4.75,1,1,
	38.875,39,3.875,1,1, 52.875,39,3.875,1,1, 79.5,39,3.875,1,1, 12.25,39,3.875,1,1, 53.75,40,3,1,1,
	12.625,40,3.125,1,1, 79.875,40,3.125,1,1, 38.875,40,3,1,1, 80.375,41,2.125,1,1, 13.125,41,2.125,1,1,
	38.875,41,2,1,1, 54.75,41,2,1,1, 38.875,42,1.125,1,1, 55.625,42,1.125,1,1, 80.75,42,1.375,1,1, 13.5,42,1.375,1,1,
	13,43,2.375,1,1, 80.25,43,2.375,1,1, 79.75,44,3.375,1,1, 12.5,44,3.375,1,1, 79.25,45,4.375,1,1, 12,45,4.375,1,1,
	78.75,46,5.375,1,1, 11.5,46,5.375,1,1, 11.125,47,6.125,1,1, 78.375,47,6.125,1,1, 77.875,48,7.125,1,1,
	10.625,48,7.125,1,1, 10.125,49,3.625,1,1, 77.375,49,3.625,1,1, 81.875,49,3.625,1,1, 14.625,49,3.625,1,1,
	15.25,50,3.5,1,1, 82.5,50,3.5,1,1, 76.875,50,3.5,1,1, 9.625,50,3.5,1,1, 15.875,51,3.25,1,1, 83.125,51,3.25,1,1,
	76.5,51,3.25,1,1, 9.25,51,3.25,1,1, 8.75,52,3.25,1,1, 13.75,52,0.875,1,1, 83.625,52,3.25,1,1, 81,52,0.875,1,1,
	16.375,52,3.25,1,1, 76,52,3.25,1,1, 13,53,2.375,1,1, 8.25,53,3.125,1,1, 75.5,53,3.125,1,1, 17,53,3.125,1,1,
	80.25,53,2.375,1,1, 84.25,53,3.125,1,1, 75,54,3,1,1, 79.625,54,3.625,1,1, 17.625,54,3,1,1, 84.875,54,3,1,1,
	12.375,54,3.625,1,1, 7.75,54,3,1,1, 78.875,55,5.125,1,1, 18.125,55,2.875,1,1, 74.625,55,2.875,1,1,
	85.375,55,2.875,1,1, 7.375,55,2.875,1,1, 11.625,55,5.125,1,1, 78.125,56,6.625,1,1, 86,56,2.75,1,1,
	6.875,56,2.75,1,1, 10.875,56,6.625,1,1, 18.75,56,2.75,1,1, 74.125,56,2.75,1,1, 10.25,57,7.875,1,1,
	73.625,57,2.625,1,1, 6.375,57,2.625,1,1, 19.375,57,2.625,1,1, 86.625,57,2.625,1,1, 77.5,57,7.875,1,1,
	20,58,2.5,1,1, 9.5,58,9.375,1,1, 87.25,58,2.5,1,1, 5.875,58,2.5,1,1, 76.75,58,9.375,1,1, 73.125,58,2.5,1,1,
	76,59,10.875,1,1, 72.75,59,2.375,1,1, 8.75,59,10.875,1,1, 5.5,59,2.375,1,1, 20.5,59,2.375,1,1, 87.75,59,2.375,1,1,
	8.125,60,12.125,1,1, 5.5,60,1.75,1,1, 75.375,60,12.125,1,1, 88.375,60,1.75,1,1, 21.125,60,1.75,1,1,
	72.75,60,1.75,1,1, 72.75,61,1.125,1,1, 74.625,61,13.625,1,1, 21.75,61,1.125,1,1, 89,61,1.125,1,1,
	5.5,61,1.125,1,1, 7.375,61,13.625,1,1, 89.5,62,0.625,1,1, 22.25,62,0.625,1,1, 72.75,62,0.625,1,1,
	5.5,62,0.625,1,1, 74,62,14.875,4,1, 81.5,66,7.375,1,1, 74,66,7.375,1,1, 74,67,6.5,1,1, 82.375,67,6.5,1,1,
	74,68,5.625,1,1, 83.25,68,5.625,1,1, 84.25,69,4.625,1,1, 74,69,4.625,1,1, 64.875,69,0.875,1,1,
	29.875,69,0.875,1,1, 85.125,70,3.75,1,1, 29.125,70,2.25,1,1, 74,70,3.75,1,1, 64.25,70,2.25,1,1, 86,71,2.875,1,1,
	63.5,71,3.625,1,1, 28.5,71,3.625,1,1, 74,71,2.875,1,1, 74,72,2,1,1, 86.875,72,2,1,1, 62.75,72,5.125,1,1,
	27.75,72,5.125,1,1, 27,73,6.5,1,1, 87.875,73,1,1,1, 62.125,73,6.5,1,1, 74,73,1,1,1, 6.75,62,14.875,13,1,
	26.25,74,8,1,1, 61.375,74,8,1,1, 6.75,75,6.875,1,1, 25.625,75,9.375,1,1, 60.625,75,9.375,1,1, 14.75,75,6.875,1,1,
	60,76,10.75,1,1, 24.875,76,10.75,1,1, 6.75,76,5.875,1,1, 15.75,76,5.875,1,1, 24.5,77,11.5,1,1, 6.75,77,5,1,1,
	16.625,77,5,1,1, 6.75,78,4.125,1,1, 30.75,78,5.25,1,1, 17.5,78,4.125,1,1, 24.5,78,5.375,1,1, 24.5,79,4.5,1,1,
	6.75,79,3.25,1,1, 18.375,79,3.25,1,1, 31.625,79,4.375,1,1, 24.5,80,3.625,1,1, 19.375,80,2.25,1,1,
	6.75,80,2.25,1,1, 32.5,80,3.5,1,1, 6.75,81,1.375,1,1, 20.25,81,1.375,1,1, 33.375,81,2.625,1,1, 24.5,81,2.625,1,1,
	6.75,82,0.5,1,1, 21.125,82,0.5,1,1, 34.25,82,1.75,1,1, 24.5,82,1.75,1,1, 24.5,83,0.875,1,1, 35.25,83,0.75,1,1,
	59.625,77,11.5,13,1, 59.625,90,5,1,1, 66,90,5.125,1,1, 67,91,4.125,1,1, 59.625,91,4,1,1, 67.875,92,3.25,1,1,
	59.625,92,3.125,1,1, 68.875,93,2.25,1,1, 59.625,93,2.25,1,1, 59.625,94,1.375,1,1, 69.75,94,1.375,1,1,
	70.625,95,0.5,1,1, 59.625,95,0.5,1,1, 3.75,125,88.125,1,1, 3.125,126,89.375,1,1, 2.5,127,90.625,1,1,
	2,128,91.625,1,1, 1.375,129,92.875,1,1, 0.875,130,93.875,1,1, 0.25,131,95.125,1,1, 46.875,37,1.875,1,2,
	45.875,38,3.875,1,2, 45,39,5.625,1,2, 44.125,40,7.375,1,2, 43.25,41,9.125,1,2, 42.25,42,11.125,1,2,
	41.375,43,12.875,1,2, 40.5,44,14.625,1,2, 39.5,45,16.625,1,2, 80.875,69,1.125,1,2, 80,70,2.875,1,2,
	79.125,71,4.625,1,2, 78.25,72,6.375,1,2, 77.25,73,8.375,1,2, 76.375,74,10.125,1,2, 75.5,75,11.875,1,2,
	74.625,76,13.625,1,2, 14,77,0.375,1,2, 13.125,78,2.125,1,2, 12.25,79,3.875,1,2, 11.25,80,5.875,1,2,
	10.375,81,7.625,1,2, 29.5,81,1.625,1,2, 28.5,82,3.5,1,2, 9.5,82,9.375,1,2, 27.625,83,5.375,1,2,
	8.625,83,11.125,1,2, 26.625,84,7.25,1,2, 7.625,84,13.125,1,2, 25.75,85,9,1,2, 24.875,86,10.75,1,2,
	65,92,0.625,1,2, 64.125,93,2.375,1,2, 63.25,94,4.25,1,2, 62.375,95,6,1,2, 61.375,96,7.875,1,2, 60.5,97,9.75,1,2,
	38.875,46,17.875,76,2, 74,77,14.875,45,2, 6.75,85,14.875,37,2, 24.5,87,11.5,35,2, 59.625,98,11.5,24,2,
}
local LOGO_X, LOGO_Y = 1792, 62
local LOGO_COLOR = { { 255, 233, 223, 201 }, { 255, 232, 121, 43 } }
local _logo = nil
mod.logo_shown = function(widgets)                 -- is the page showing this mod's settings?
	for i = 1, #(widgets or {}) do
		local e = widgets[i].content and widgets[i].content.entry
		if e and e.mod_name then return e.mod_name == "conductor" end
	end
	return false
end
mod.draw_logo = function(ui_renderer)
	if not mod._logo_on or not ui_renderer then return end
	local UIWidget = require("scripts/managers/ui/ui_widget")
	if not _logo then
		local passes = {}
		for i = 1, #LOGO, 5 do
			passes[#passes + 1] = { pass_type = "rect", style = { size = { LOGO[i + 2], LOGO[i + 3] },
				offset = { LOGO_X + LOGO[i], LOGO_Y + LOGO[i + 1], 80 }, color = LOGO_COLOR[LOGO[i + 4]] } }
		end
		_logo = UIWidget.init("conductor_logo", UIWidget.create_definition(passes, "screen"))
	end
	UIWidget.draw(_logo, ui_renderer)
end
end
-- <<< logo v1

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
mod.strip_path = temp_dir .. "\\conductor_strip.txt"     -- 2026-12-14: the AI strip (conductor/ai_strip.py)
-- the strip's drawing, fresh on every load (here, not its own file: DMF only finds files that existed at game start)
do
-- >>> AI strip drawing v3 (2026-12-18): the marking page's timeline (review/mark.html), live, with the anticipation.
-- User: "this is the bar I want to see built into the mod overlay as well, with the anticipation ... to the same level
-- of fidelity". Lanes, top to bottom, as on the marking page:
--   GAME · crowd level   the crowd level as a filled orange area, boss stretches tinted, game moments as lines (major red
--                        full height, medium amber, minor grey ticks) with their names; arrivals ahead as targets with
--                        a line from "now" into them: solid = measured by enemy tracking, hollow = the net's forecast
--   song band            the song heard by name, the planned next song after it (no note glyph: the game font may lack it)
--   CONDUCTOR            song changes (blue diamonds), jumps (purple diamonds), drums / bass / melody turned down
--                        (teal triangles), hits (gold ticks); hollow = planned, not yet heard; bar = the blend's length
--   parts                the song's part (coloured strip, bar lines ahead), then drums / bass / melody: brighter = in,
--                        red dash = taken out
--   INTENSITY            how intense the part is (blue steps, named), the crowd level under it, the music's loudness (white)
-- Display only. Built here (re-run on every load of conductor.lua) as its own widget, so a soft reload updates it in place.
local UIWidget_ = require("scripts/managers/ui/ui_widget")
local W, H = 1400, 160
local PAST, AHEAD = 16, 24
local PPS = W / (PAST + AHEAD)
local NOW_X = PAST * PPS
local NR, NT = 600, 48             -- shapes / words the widget holds (the UI walks every one, every frame)
local HEAD_H = 20
-- 2026-12-18 user: the crowd level and the intensity in ONE lane, layered, in half the room the two took
local GY0, GY1 = 24, 76            -- game crowd level + the music's intensity, over each other
local IY0, IY1 = GY0, GY1
local SY0, SY1 = 80, 96            -- song band
local MY0, MY1 = 97, 119           -- conductor moves
local QY0, QY1 = 123, 129          -- the song's part strip
local PY0, PH = 130, 9             -- drums / bass / melody rows (27 px, as on the marking page)
local VER = 4                      -- 4: fewer slots (a new widget is made when this changes)

local ROLE_COL = { [0] = { 70, 130, 200 }, { 80, 180, 175 }, { 225, 195, 80 }, { 245, 145, 60 }, { 235, 70, 50 }, { 240, 60, 180 } }
local ROLE_PART = { [0] = "calm part", "bridge", "build-up", "fight part", "big part", "peak" }   -- mark_audition.ROLE
local ROLE_UP = { [0] = 0, 0, 1, 2, 3, 4 }                                                       -- gpu_routes.UP
local MOMENT = { crowd = "crowd arrives", back = "crowd is back", boss = "boss", grabbed = "grabbed", down = "you go down",
	dead = "you die", thrown = "thrown", special_new = "new special", elites = "elites", coming = "crowd on its way",
	cleared = "crowd cleared", special = "special", kills = "kill burst", freed = "freed", up = "back up",
	moved_on = "moved on", long_enough = "long fight" }                                          -- mark.html MOMENT
local TIERC = { [0] = { 255, 90, 106 }, { 240, 165, 74 }, { 93, 104, 119 } }                     -- major medium minor
local ACC = { hit = "hit", big = "big hit", fill = "drum fill", riser = "riser", hook = "hook", stinger = "stinger",
	hot = "insert", calm = "insert", out = "drums out" }
local TROW = { first = 0, crowd = 0, arrival = 0, bulk = 1, horde = 1, boss = 2, special = 3, caught = 3, clears = 4 }
local TCOL = { first = { 150, 230, 255 }, crowd = { 250, 160, 60 }, arrival = { 250, 160, 60 }, bulk = { 240, 70, 50 },
	horde = { 240, 70, 50 }, boss = { 235, 60, 175 }, special = { 250, 150, 60 }, caught = { 190, 120, 245 },
	clears = { 110, 230, 120 } }
local E_WORD = { first = "first enemy", crowd = "crowd", bulk = "horde", boss = "boss" }
local F_WORD = { horde = "horde", boss = "boss", special = "special", caught = "grab", clears = "clear", arrival = "incoming" }
local STATE_COL = { CALM = { 70, 130, 200 }, ENEMIES_NEAR = { 225, 195, 80 }, FIGHT = { 245, 145, 60 }, HORDE = { 235, 70, 50 },
	BOSS = { 240, 60, 180 } }
local WHITE, BLACK, GOLD, AMBER = { 255, 255, 255 }, { 0, 0, 0 }, { 255, 205, 90 }, { 255, 170, 60 }
local ORANGE, SONGC, SONGT, HITC = { 240, 138, 74 }, { 106, 169, 214 }, { 207, 227, 245 }, { 255, 210, 122 }
local PARTC, JUMPC, LABBG, LABC = { 127, 209, 194 }, { 197, 139, 224 }, { 22, 28, 36 }, { 147, 160, 177 }
local REDC, STEPC, STEPT, LOUDC = { 224, 96, 90 }, { 124, 196, 255 }, { 169, 216, 255 }, { 230, 235, 241 }
local GRID = { 42, 50, 62 }
local CH = "0123456789abcdefghijklmnopqrstuvwxyz"

local function definition()
	local passes = {}
	for i = 1, NR do
		passes[#passes + 1] = { pass_type = "rect", style_id = "r" .. i,
			style = { size = { 0, 0 }, offset = { 0, 0, 1 + math.floor(i / 150) }, color = { 0, 0, 0, 0 } } }
	end
	for i = 1, NT do
		passes[#passes + 1] = { pass_type = "text", value_id = "t" .. i, style_id = "t" .. i, value = "",
			style = { font_type = "proxima_nova_bold", font_size = 12, text_vertical_alignment = "center",
				text_horizontal_alignment = "left", size = { 320, 18 }, offset = { 0, 0, 14 },
				text_color = { 0, 255, 255, 255 }, drop_shadow = true } }
	end
	return UIWidget_.create_definition(passes, "conductor_strip")
end

-- the file: parsed 10 times a second, turned into numbers once (the drawing below runs every frame)
local function read_strip()
	local io_ = mod.viz_io
	if not io_ then return nil end
	local f = io_.open(mod.strip_path, "r")
	if not f then return nil end
	local d = { P = {}, V = {}, N = {}, L = {}, B = {}, A = {}, C = {}, M = {}, E = {}, F = {}, R = {},
		G = {}, K = {}, S = {}, U = {}, D = {}, O = {} }
	local ver, stamp
	for line in f:lines() do
		local k, rest = line:match("^(%S+) ?(.*)$")
		if k == "v" then ver = tonumber(rest)
		elseif k == "t" then stamp = tonumber(rest)
		elseif k == "n" then d.n = tonumber(rest)
		elseif k == "w" then d.w = tonumber(rest)
		elseif k == "X" then d.X = rest
		elseif k == "Z" then d.Z = rest      -- "cpu": the net runs on the processor (2026-12-20)
		elseif k == "H" then
			local s, c, a, b, m = rest:match("^(%S+) (%S+) (%S+) (%S+) (%S+)")
			d.H = { s, tonumber(c) or 0, tonumber(a) or 1, tonumber(b) or 1, tonumber(m) or 1 }
		elseif k == "I" then
			local a, st, s = rest:match("^(%S+) (%S+) (%S+)")
			if a then
				local lv = {}
				for i = 1, #s do
					local ch = s:sub(i, i)
					lv[i] = ch == "." and -1 or ((CH:find(ch, 1, true) or 1) - 1) / 35
				end
				d.I = { tonumber(a), tonumber(st), lv }
			end
		elseif k == "S" then
			local a, title = rest:match("^(%S+) (.*)$")
			if a then d.S[#d.S + 1] = { tonumber(a), title } end
		elseif k == "L" then
			local a, b, dk, kind, txt = rest:match("^(%S+) (%S+) (%S+) (%S+) ?(.*)$")
			if a then d.L[#d.L + 1] = { tonumber(a), tonumber(b), tonumber(dk), kind, txt } end
		elseif k == "V" or k == "N" or k == "P" then
			-- the v2 decks: not drawn by v3
		elseif k and d[k] then
			local row = {}
			for w in rest:gmatch("%S+") do row[#row + 1] = tonumber(w) or w end
			d[k][#d[k] + 1] = row
		end
	end
	f:close()
	local now = mod.now_unix and mod.now_unix()
	if ver ~= 2 or not stamp or (now and now - stamp > 3) then return nil end
	return d
end

local S, n, nt
local SM, FDT = {}, 0          -- arrival targets glide (the game updates them in steps, twice a second)

local function glide(key, abs_t)
	local v = SM[key]
	if not v or math.abs(v - abs_t) > 6 then v = abs_t else v = v + (abs_t - v) * math.min(1, FDT * 3) end
	SM[key] = v
	return v
end

local function rect(x, y, w, h, a, c)
	if n >= NR or a <= 0 then return end
	if x < 0 then w = w + x; x = 0 end
	if x + w > W then w = W - x end
	if w <= 0 or h <= 0 then return end
	n = n + 1
	local s = S["r" .. n]
	s.offset[1], s.offset[2] = x, y
	s.size[1], s.size[2] = w, h
	local col = s.color
	col[1], col[2], col[3], col[4] = math.min(255, math.floor(a)), c[1], c[2], c[3]
end

local function text(str, x, y, size, a, c, align, w)
	if nt >= NT or a <= 0 or not str or str == "" then return end
	w = w or 320
	if align == "right" then x = x - w elseif align == "center" then x = x - w / 2 end
	if x > W - 10 or x + w < 10 then return end
	nt = nt + 1
	local s = S["t" .. nt]
	mod._strip_w.content["t" .. nt] = str
	s.offset[1], s.offset[2] = x, y
	s.size[1], s.size[2] = w, size + 6
	s.font_size = size
	s.text_horizontal_alignment = align or "left"
	local col = s.text_color
	col[1], col[2], col[3], col[4] = math.min(255, math.floor(a)), c[1], c[2], c[3]
end

local function X(t) return NOW_X + t * PPS end

local function span(a, b, y, h, al, c)
	local x0, x1 = X(a), X(b)
	rect(x0, y, math.max(1, x1 - x0), h, al, c)
end

local function ring(cx, cy, r, th, al, c)
	rect(cx - r, cy - r, 2 * r, th, al, c)
	rect(cx - r, cy + r - th, 2 * r, th, al, c)
	rect(cx - r, cy - r, th, 2 * r, al, c)
	rect(cx + r - th, cy - r, th, 2 * r, al, c)
end

local function diamond(cx, cy, r, al, c, hollow)       -- in 2 px rows (the UI draws rectangles only)
	for y = -r, r - 1, 2 do
		local hw = r - math.abs(y + 1)
		if hollow then
			rect(cx - hw - 1, cy + y, 2, 2, al, c)
			rect(cx + hw - 1, cy + y, 2, 2, al, c)
		else
			rect(cx - hw, cy + y, 2 * hw, 2, al, c)
		end
	end
end

local function tri_down(cx, top, r, al, c)
	for y = 0, 2 * r - 1, 2 do
		local hw = r * (1 - y / (2 * r))
		rect(cx - hw, top + y, math.max(1, 2 * hw), 2, al, c)
	end
end

local function fit(str, px, size)                     -- words cut to the room they have (whole UTF-8 characters)
	local room = math.floor(px / ((size or 12) * 0.56))
	if #str <= room then return str end
	if room < 4 then return "" end
	local k = room - 2
	while k > 1 and str:byte(k + 1) and str:byte(k + 1) >= 128 and str:byte(k + 1) < 192 do k = k - 1 end
	return str:sub(1, k) .. ".."
end

local function lane_label(str, y, h, c, w)
	rect(0, y, w or 80, h, 235, LABBG)
	text(str, 6, y + h / 2 - 8, 11, 240, c)
end

local function draw(d, sh)
	local fut = function(t) return t > 0 and 0.55 or 1 end          -- what is planned, not yet heard: dimmer
	-- frame, the future tinted, the header
	rect(0, 0, W, H, 165, BLACK)
	rect(0, 0, W, 1, 160, GOLD)
	rect(NOW_X, HEAD_H + 2, W - NOW_X, H - HEAD_H - 2, 12, WHITE)
	text("CONDUCTOR AI", 8, 1, 14, 255, GOLD)
	if d.H then
		local c = STATE_COL[d.H[1]] or WHITE
		rect(118, 4, 10, 12, 255, c)
		text(d.H[1]:gsub("_", " "), 134, 1, 13, 240, WHITE)
		local labels = { "drums", "bass", "melody" }
		for i = 1, 3 do
			local x = W - 330 + (i - 1) * 110
			text(labels[i], x, 1, 11, 200, LABC)
			rect(x + 50, 7, 50, 7, 60, WHITE)
			rect(x + 50, 7, 50 * math.max(0, math.min(1, d.H[2 + i])), 7, 230, PARTC)
		end
	end
	if d.X then text("next:  " .. d.X:lower(), 300, 1, 13, 255, GOLD, "left", 600) end
	if d.Z == "cpu" then text("CPU", W - 375, 1, 13, 255, AMBER) end

	-- the song's parts as runs: the file can give one part in several pieces; one run, one name (user: "build up, build
	-- up, build up...")
	local runs = {}
	for _, u in ipairs(d.U) do
		local r = runs[#runs]
		if r and r[3] == u[3] and u[1] - r[2] < 1.5 then r[2] = math.max(r[2], u[2])
		else runs[#runs + 1] = { u[1], u[2], u[3] } end
	end
	-- INTENSITY, under the crowd level in the same lane: the part's intensity (blue steps), the music's loudness (white)
	local ih = IY1 - IY0 - 3
	for _, u in ipairs(runs) do
		local a, b, role = u[1] + sh, u[2] + sh, u[3]
		local h = (0.12 + 0.88 * (ROLE_UP[role] or 0) / 4) * ih
		local al = fut(a)
		span(a, b, IY1 - h, h, 30 * al, STEPC)
		span(a, b, IY1 - h, 1.5, 255 * al, STEPC)
		local xa, xb = math.max(X(a), 0), X(b)
		if xb - xa > 64 then text(ROLE_PART[role] or "", xa + 4, IY1 - 13, 10, 225 * al, STEPT, "left", xb - xa - 6) end
	end
	-- (2026-12-18 user: the white loudness line "is all over the joint and doesn't mean anything": dropped; it was also
	-- most of the overlay's shapes)
	-- GAME · crowd level, over it
	for _, k in ipairs(d.K) do span(k[1] + sh, k[2] + sh, GY0, GY1 - GY0, 34, TIERC[0]) end
	local gh = GY1 - GY0 - 3
	local py
	for i, g in ipairs(d.G) do
		local t0 = g[1] + sh
		local t1 = d.G[i + 1] and d.G[i + 1][1] + sh or math.min(sh, t0 + 0.3)
		local h = (g[2] or 0) / 3 * gh
		local y = GY1 - h
		if h >= 0.5 then span(t0, math.max(t0 + 0.05, t1), y, h, 64, ORANGE) end
		span(t0, math.max(t0 + 0.05, t1), y - 1, 1.5, 255, ORANGE)
		if py and math.abs(py - y) > 1 then rect(X(t0), math.min(py, y), 1.2, math.abs(py - y), 255, ORANGE) end
		py = y
	end
	local last_med = -1e9
	for _, m in ipairs(d.M) do
		local x, tier = X(m[1] + sh), m[2]
		local c = TIERC[tier] or TIERC[2]
		local word = MOMENT[m[4]] or tostring(m[4]):gsub("_", " ")
		if tier >= 2 then
			rect(x, GY1 - 8, 1.5, 8, 255, c)
		else
			rect(x - 0.5, GY0, tier == 0 and 2 or 1.5, GY1 - GY0, 255, c)
			local row = tier == 0 and 0 or (1 + ((x - last_med < 90) and 1 or 0))
			if tier == 1 then last_med = x end
			text(word, x + 4, GY0 + row * 13 - 2, tier == 0 and 12 or 11, 245, c, "left", 160)
		end
	end
	-- anticipation: arrivals ahead, a target with a line from now into it (solid = measured, hollow = forecast)
	for _, e in ipairs(d.E) do
		local t = glide("E" .. e[2], d.n + e[1]) - d.n + sh
		if t > 0 then
			local c = TCOL[e[2]] or WHITE
			local y = GY0 + 7 + 10 * (TROW[e[2]] or 0)
			local x = X(t)
			rect(NOW_X, y, x - NOW_X, 1, 200, c)
			rect(x, y - 7, 1, 15, 230, c)
			rect(x - 4, y - 4, 9, 9, 240, c)
			text(string.format("%s %.0fs", E_WORD[e[2]] or "", t), x + 8, y - 8, 11, 240, c, "left", 140)
		end
	end
	for _, f in ipairs(d.F) do
		local t = glide("F" .. f[2], d.n + f[1]) - d.n + sh
		if t > 0 then
			local c = TCOL[f[2]] or WHITE
			local y = GY0 + 7 + 10 * (TROW[f[2]] or 0)
			local x, a = X(t), 255 * math.min(1, 0.35 + f[3])
			rect(NOW_X, y, x - NOW_X, 1, a * 0.45, c)
			ring(x, y, 6, 2, a, c)
			text(string.format("%s? %d%%", F_WORD[f[2]] or "", math.floor(f[3] * 100 + 0.5)), x + 9, y - 8, 11, a, c, "left", 140)
		end
	end
	-- reactions: the moment -> where the AI's answer landed (amber, between the game and the music)
	for _, r in ipairs(d.R) do
		local xa, xb = X(r[1] + sh), X(r[2] + sh)
		rect(xa, GY1 + 1, math.max(1, xb - xa), 2, 220, AMBER)
		rect(xb - 1, GY1 - 2, 2, 6, 220, AMBER)
	end

	-- the song band
	for i, s in ipairs(d.S) do
		local a = s[1] + sh
		local b = d.S[i + 1] and d.S[i + 1][1] + sh or AHEAD
		local xa, xb = X(a), X(b)
		if xb > 0 and xa < W then
			rect(xa, SY0, xb - xa - 1, SY1 - SY0, (i % 2 == 0 and 48 or 28) * (a > 0 and 1.6 or 1), SONGC)
			if xb - math.max(xa, 0) > 60 then
				local room = math.min(420, xb - math.max(xa, 0) - 10)
				text(fit(s[2], room, 12), math.max(xa, 0) + 6, SY0 - 1, 12, 245 * fut(a), SONGT, "left", room)
			end
		end
	end

	-- CONDUCTOR: the moves
	local mid = (MY0 + MY1) / 2
	local labs = {}
	local function mlabel(str, x, c, al) labs[#labs + 1] = { x, str, c, al } end
	for _, l in ipairs(d.L) do
		local a, b, kind = l[1] + sh, l[2] + sh, l[4]
		local xa, xb = X(a), X(b)
		local planned = l[1] > 0
		local al = planned and 200 or 255
		if kind == "song" or kind == "jump" then
			local c = kind == "song" and SONGC or JUMPC
			if xb - xa > 2 then rect(xa, mid - 3, xb - xa, 6, planned and 70 or 140, c) end
			if kind == "song" then rect(xa - 1, SY0, 2, MY1 - SY0, al, c) end
			diamond(xa, mid, 7, al, c, planned)
			local word
			if kind == "song" then word = planned and "planned song change" or "song change"
			else
				local to = (l[5] or ""):match("JUMP → (%S+)")
				local rw = { CALM = "calm part", BRIDGE = "bridge", BUILD = "build-up", FIGHT = "fight part", HORDE = "big part", PEAK = "peak" }
				word = "jump" .. (to and rw[to] and (" → " .. rw[to]) or "")
				if planned then word = "planned " .. word end
			end
			mlabel(word, xa + 10, c, al)
		elseif kind == "loop" then
			rect(xa - 0.5, MY0 + 2, 1.5, 6, 200, PARTC)
		end
	end
	for _, o in ipairs(d.O) do
		local x = X(o[1] + sh)
		tri_down(x, mid - 5, 5, 255, PARTC)
		mlabel(o[2] .. (o[3] == 0 and " taken out" or " turned down"), x + 8, PARTC, 240)
	end
	for _, a in ipairs(d.A) do
		local t0, t1, k = a[1] + sh, a[2] + sh, a[3]
		local al = 255 * fut(t0)
		if k == "riser" or k == "fill" then                 -- the build into the hit, then the hit
			local L = (t1 - t0) / 4
			for i = 1, 4 do span(t0 + (i - 1) * L, t0 + i * L, MY1 - 1 - 2.5 * i, 2.5 * i, al * 0.6, HITC) end
			rect(X(t1) - 1.5, mid - 5, 3, 10, al, HITC)
		elseif k == "out" then
			tri_down(X(t0), mid - 5, 5, 255, PARTC)
		else
			if k == "hook" or k == "hot" or k == "calm" then span(t0, t1, MY1 - 4, 2.5, al * 0.7, HITC) end
			local big = k == "big" or k == "stinger"
			rect(X(t0) - 1, big and MY0 + 1 or mid - 5, 2, big and MY1 - MY0 - 2 or 10, al, HITC)
		end
		if k ~= "hit" then mlabel(ACC[k] or k, X(k == "riser" and t1 or t0) + 6, HITC, al) end
	end

	table.sort(labs, function(p, q) return p[1] < q[1] end)
	local free = -1e9
	for i, l in ipairs(labs) do
		local nxt = labs[i + 1] and labs[i + 1][1] or W
		if l[1] >= free then
			local room = math.max(nxt - l[1] - 6, 90)
			local str = fit(l[2], math.min(room, 170), 11)
			if str ~= "" then
				text(str, l[1], mid - 8, 11, l[4], l[3], "left", 170)
				free = l[1] + #str * 6.2 + 6
			end
		end
	end

	-- the song's parts, bar lines, drums / bass / melody
	for _, u in ipairs(runs) do
		local a, b = u[1] + sh, u[2] + sh
		span(a, b, QY0, QY1 - QY0, (a > 0 and 150 or 235), ROLE_COL[u[3]] or ROLE_COL[0])
	end
	for _, b in ipairs(d.B) do
		local x = X(b[1] + sh)
		if x > NOW_X then
			rect(x, QY0, 1, QY1 - QY0, 160, BLACK)
			rect(x, PY0, 1, 3 * PH, 70, GRID)
		end
	end
	for k = 1, 3 do
		local y = PY0 + (k - 1) * PH
		for i, r in ipairs(d.D) do
			local a = r[1] + sh
			local b = d.D[i + 1] and d.D[i + 1][1] + sh or AHEAD
			local lv = math.max(0, math.min(1, r[k + 1] or 1))
			if b > a then
				-- the past as heard; what is ahead (the level now, and ramps the player already has) dimmer
				local a0, b0 = a, math.min(b, 0)
				if b0 > a0 then span(a0, b0, y + 1, PH - 2, 255 * (0.08 + 0.62 * lv), PARTC) end
				local a1 = math.max(a, 0)
				if b > a1 then span(a1, b, y + 1, PH - 2, 140 * (0.08 + 0.62 * lv), PARTC) end
				if lv <= 0.15 then span(a, b, y + PH / 2 - 1, 2, 255, REDC) end
			end
		end
	end

	-- lane labels (as on the marking page), now
	lane_label("CONDUCTOR", MY0 + 5, MY1 - MY0 - 10, SONGC)
	rect(0, PY0, 52, 3 * PH, 235, LABBG)
	local pn = { "drums", "bass", "melody" }
	for k = 1, 3 do text(pn[k], 5, PY0 + (k - 1) * PH - 4, 10, 235, LABC, "left", 60) end
	rect(0, GY0 + 1, 150, 14, 235, LABBG)
	text("crowd", 6, GY0 + 1, 11, 240, ORANGE)
	text("music intensity", 52, GY0 + 1, 11, 240, STEPC)
	rect(NOW_X - 1, HEAD_H + 2, 2, H - HEAD_H - 2, 235, WHITE)
	tri_down(NOW_X, HEAD_H + 1, 6, 255, WHITE)            -- the playhead, as on the marking page
end

mod.strip_update = function(self, dt)
	if not self._v3_said then self._v3_said = true; mod:info("[Conductor] AI strip v3 drawing (marking-page lanes)") end
	if not self._clock then self._read_t, self._clock, self._fresh = 0, 0, 0 end
	-- this version's own widget (shapes + words), made once per version, the element's first one hidden
	if self._strip_ver ~= VER then
		local old = self._widgets_by_name.strip
		if old then old.visible = false end
		if self._strip2 then
			for i, w in ipairs(self._widgets) do if w == self._strip2 then table.remove(self._widgets, i) break end end
		end
		local w = UIWidget_.init("conductor_strip2", definition())
		self._widgets[#self._widgets + 1] = w
		self._widgets_by_name.conductor_strip2 = w
		self._strip2, self._strip_ver = w, VER
	end
	local w = self._strip2
	self._clock = self._clock + dt
	self._fresh = self._fresh + dt
	self._read_t = self._read_t + dt
	if self._read_t >= 0.1 then
		self._read_t = 0
		local d = read_strip()
		if d and d.n then
			local off = d.n - self._clock      -- a file is read some time after it was written: the smallest lag is the truth
			if not self._off or off > self._off or self._off - off > 1 then self._off = off end
			self._d, self._fresh = d, 0
		elseif self._fresh > 3 then
			self._d = nil
		end
	end
	if self._off then self._off = self._off - 0.002 * dt end
	if not self._d or not self._off then
		w.visible = false
		return
	end
	w.visible = true
	S, n, nt, FDT = w.style, 0, 0, dt
	mod._strip_w = w
	local age = (self._clock + self._off) - self._d.n
	local ok, err = pcall(draw, self._d, -math.max(0, math.min(age, 1.5)))
	if not ok and not self._told then
		self._told = true
		mod:info("[Conductor] AI strip: %s", tostring(err))
	end
	for i = n + 1, NR do
		local s = S["r" .. i]
		if s.size[1] == 0 then break end
		s.size[1], s.size[2] = 0, 0
		s.color[1] = 0
	end
	for i = nt + 1, NT do
		if w.content["t" .. i] == "" then break end
		w.content["t" .. i] = ""
	end
	w.dirty = true
end
-- <<< AI strip drawing v3
end
-- ─── The HUD switch (2026-12-19): "Show the Conductor HUD", default off ──────────────────────────────────────────
-- Everything Conductor draws is one switch: the strip across the top, the decision list under the kill feed and the
-- playlist download bar. Chat lines are not HUD. validation_function is asked by the game's HUD when it builds its
-- elements, so while off nothing of ours is created, updated or drawn. A change re-injects the three elements.
local HUD_ON = function() return mod:get("show_hud") == true end
local HUD_ELEMENTS = {
	{ class_name = "HudElementConductorStrip", filename = "conductor/scripts/mods/conductor/HudElementConductorStrip",
	  use_hud_scale = true, visibility_groups = { "alive", "dead", "tactical_overlay" }, validation_function = HUD_ON },
	{ class_name = "HudElementConductorViz", filename = "conductor/scripts/mods/conductor/HudElementConductorViz",
	  use_hud_scale = true, visibility_groups = { "alive", "dead", "tactical_overlay" }, validation_function = HUD_ON },
	{ class_name = "HudElementConductorProgress", filename = "conductor/scripts/mods/conductor/HudElementConductorProgress",
	  use_hud_scale = true, visibility_groups = { "alive", "dead", "tactical_overlay", "communication_wheel" }, validation_function = HUD_ON },
}

mod.refresh_hud = function()
	local dmf = get_mod("DMF")
	if dmf and dmf.remove_injected_hud_elements then pcall(dmf.remove_injected_hud_elements, mod) end   -- first: a second register throws "already exists"
	for _, def in ipairs(HUD_ELEMENTS) do
		local ok, err = pcall(mod.register_hud_element, mod, def)
		if not ok then mod:info("[Conductor] HUD element %s: %s", def.class_name, tostring(err)) end
	end
end
mod.toggle_hud = function()
	mod:set("show_hud", not (mod:get("show_hud") == true), true)     -- true: on_setting_changed runs
end
mod.refresh_hud()

mod.on_setting_changed = function(setting_id)
	if type(setting_id) == "string" and setting_id:sub(1, 8) == "dv_open_" then return end   -- the list's open / closed rows (also nil from on_enabled)
	if setting_id == "show_hud" then mod.refresh_hud() end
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
