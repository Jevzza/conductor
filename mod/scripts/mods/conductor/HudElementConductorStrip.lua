-- Conductor AI strip (2026-12-14). User: an overlay only we see, across the top of the screen, showing everything the
-- AI is doing - song changes, jumps, inserted hooks, arriving specials it times to, anticipation as a target point with
-- a line running into it. Pictures, not text. Fed by the app: %TEMP%\conductor_strip.txt (conductor/ai_strip.py).
--
-- The drawing itself lives in conductor.lua (mod.strip_update, "AI strip drawing"): the crowd level and game moments, the
-- song band, the Conductor's moves, the song's parts with drums / bass / melody, and the arrivals it anticipates. This file
-- is only the element the game's HUD builds; it is created only while "Show the Conductor HUD" is on.
local mod = get_mod("conductor")

local UIWorkspaceSettings = require("scripts/settings/ui/ui_workspace_settings")

local W, H = 1400, 124

local scenegraph_definition = {
	screen = UIWorkspaceSettings.screen,
	conductor_strip = {
		parent = "screen",
		vertical_alignment = "top",
		horizontal_alignment = "center",
		size = { W, H },
		position = { 0, 46, 890 },
	},
}

local widget_definitions = {}              -- the drawing makes its own widget (conductor.lua)

local HudElementConductorStrip = class("HudElementConductorStrip", "HudElementBase")

HudElementConductorStrip.init = function(self, parent, draw_layer, start_scale)
	HudElementConductorStrip.super.init(self, parent, draw_layer, start_scale, {
		scenegraph_definition = scenegraph_definition,
		widget_definitions = widget_definitions,
	})
	self._read_t, self._d = 0, nil
	self._clock, self._off, self._fresh = 0, nil, 0     -- our own smooth clock and the app's clock against it
end

HudElementConductorStrip.update = function(self, dt, t, ui_renderer, render_settings, input_service)
	HudElementConductorStrip.super.update(self, dt, t, ui_renderer, render_settings, input_service)
	if mod.strip_update then mod.strip_update(self, dt) end
end

return HudElementConductorStrip
