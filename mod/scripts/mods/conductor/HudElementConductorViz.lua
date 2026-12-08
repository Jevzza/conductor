-- Conductor decision feed v3 (2026-12-05). User: no telemetry graph - just show when transitions happen, when
-- it decides to remix, and when it picks a moment. Kill-feed style, top right under the kill feed: newest on
-- top, each line fades out after a while. Fed by the app: %TEMP%\conductor_viz.txt (conductor/viz.py, v 3).
local mod = get_mod("conductor")

local UIWorkspaceSettings = require("scripts/settings/ui/ui_workspace_settings")
local UIWidget = require("scripts/managers/ui/ui_widget")

local W = 520
local ROW_H = 24
local NL = 5                   -- lines shown
local SHOW_S = 12              -- a line stays this long ...
local FADE_S = 3               -- ... then fades out over this
local FONT = 17
local CHAR_W = 8.6             -- rough width per character at FONT, for the line backgrounds

local KIND_COL = {
	song = { 255, 190, 70 }, part = { 120, 230, 210 }, layered = { 200, 140, 240 }, remix = { 90, 160, 255 },
	back = { 235, 235, 235 }, rest = { 170, 170, 170 }, boss = { 235, 90, 205 }, stinger = { 255, 120, 120 },
}

local scenegraph_definition = {
	screen = UIWorkspaceSettings.screen,
	conductor_viz = {
		parent = "screen",
		vertical_alignment = "top",
		horizontal_alignment = "right",
		size = { W, NL * ROW_H },
		position = { -40, 330, 900 },
	},
}

local passes = {}
for i = 1, NL do
	local y = (i - 1) * ROW_H
	passes[#passes + 1] = { pass_type = "rect", style_id = "bg" .. i,
		style = { size = { 0, ROW_H - 2 }, offset = { W, y, 0 }, color = { 0, 0, 0, 0 } } }
	passes[#passes + 1] = { pass_type = "rect", style_id = "tag" .. i,
		style = { size = { 4, ROW_H - 2 }, offset = { W - 4, y, 1 }, color = { 0, 0, 0, 0 } } }
	passes[#passes + 1] = { pass_type = "text", value_id = "tx" .. i, style_id = "tx" .. i, value = "",
		style = { font_type = "proxima_nova_bold", font_size = FONT, text_vertical_alignment = "center",
			text_horizontal_alignment = "right", size = { W - 14, ROW_H - 2 }, offset = { 0, y, 2 },
			text_color = { 255, 255, 255, 255 }, drop_shadow = true } }
end

local widget_definitions = { viz = UIWidget.create_definition(passes, "conductor_viz") }

local HudElementConductorViz = class("HudElementConductorViz", "HudElementBase")

HudElementConductorViz.init = function(self, parent, draw_layer, start_scale)
	HudElementConductorViz.super.init(self, parent, draw_layer, start_scale, {
		scenegraph_definition = scenegraph_definition,
		widget_definitions = widget_definitions,
	})
	self._timer = 0
end

local function read_feed()
	local io_ = mod.viz_io
	if not io_ then return nil end
	local f = io_.open(mod.viz_path, "r")
	if not f then return nil end
	local events, stamp, ver = {}, nil, nil
	for line in f:lines() do
		local k = line:sub(1, 1)
		if k == "v" then
			ver = tonumber(line:match("^v (%S+)"))
		elseif k == "t" then
			stamp = tonumber(line:match("^t (%S+)"))
		elseif k == "e" then
			local age, kind, text = line:match("^e (%S+) (%S+) ?(.*)$")
			if age then events[#events + 1] = { tonumber(age) or 99, kind, text or "" } end
		end
	end
	f:close()
	local now = mod.now_unix and mod.now_unix()
	if ver ~= 3 or not stamp or (now and now - stamp > 3) then
		return nil                                   -- app not running / older app: hide
	end
	return events
end

HudElementConductorViz.update = function(self, dt, t, ui_renderer, render_settings, input_service)
	HudElementConductorViz.super.update(self, dt, t, ui_renderer, render_settings, input_service)
	local w = self._widgets_by_name.viz
	local on = mod:get("visualiser") ~= false
	w.visible = on
	if not on then return end
	self._timer = self._timer + dt
	if self._timer < 0.1 then return end
	self._timer = 0
	local events = read_feed()
	if not events then
		w.visible = false
		return
	end
	local style, content = w.style, w.content
	local n = 0
	for j = #events, 1, -1 do                        -- newest first
		local e = events[j]
		if n >= NL then break end
		if e[1] < SHOW_S + FADE_S then
			n = n + 1
			local a = e[1] <= SHOW_S and 1 or math.max(0, 1 - (e[1] - SHOW_S) / FADE_S)
			local c = KIND_COL[e[2]] or { 255, 255, 255 }
			content["tx" .. n] = e[3]
			style["tx" .. n].text_color = { math.floor(255 * a), c[1], c[2], c[3] }
			local bw = math.min(W, #e[3] * CHAR_W + 24)
			local bg = style["bg" .. n]
			bg.size[1] = bw
			bg.offset[1] = W - bw
			bg.color = { math.floor(150 * a), 0, 0, 0 }
			style["tag" .. n].color = { math.floor(255 * a), c[1], c[2], c[3] }
		end
	end
	for j = n + 1, NL do
		content["tx" .. j] = ""
		style["bg" .. j].size[1] = 0
		style["tag" .. j].color = { 0, 0, 0, 0 }
	end
	w.dirty = true
end

return HudElementConductorViz
