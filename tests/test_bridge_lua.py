"""The Darktide bridge mod (mod/scripts/mods/conductor) under LuaJIT 2.1 (lupa), the game mocked.

Loads the real conductor.lua, conductor_data.lua and conductor_localization.lua. Run on the repo copy; set
CONDUCTOR_MOD_DIRS (os.pathsep-separated folders that hold those files) to run it on other copies too.
CONDUCTOR_DMF_OPTIONS (path to dmf's core/options.lua) additionally validates the widget table with the real DMF code.
"""
import json
import os

import pytest

lupa = pytest.importorskip("lupa.luajit21")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(HERE, "mod", "scripts", "mods", "conductor")
DIRS = [d for d in os.environ.get("CONDUCTOR_MOD_DIRS", DEFAULT_DIR).split(os.pathsep) if d]

PRELUDE = r'''
-- a universal stub: any field is a stub, calling it returns a stub
STUB = setmetatable({}, {})
getmetatable(STUB).__index = function() return STUB end
getmetatable(STUB).__call = function() return STUB end
getmetatable(STUB).__concat = function() return "" end
getmetatable(STUB).__lt = function() return false end
getmetatable(STUB).__le = function() return false end
getmetatable(STUB).__add = function() return 0 end
getmetatable(STUB).__sub = function() return 0 end
getmetatable(STUB).__mul = function() return 0 end

ECHO, NOTIFY, INFO, SETTINGS, REGISTERED, REMOVED, COMMANDS, SETS = {}, {}, {}, {}, {}, {}, {}, {}
OPEN_VIEW = false
local function fmt(f, ...) local ok, s = pcall(string.format, f, ...) if not ok then error("string.format: " .. tostring(s)) end return s end

local mod = {}
MOD = mod
setmetatable(mod, {__index = function(t, k)
  -- unknown methods (hook, hook_safe, ...) are no-ops; unknown fields stay nil
  if type(k) == "string" and (k == "hook" or k == "hook_safe" or k == "hook_origin" or k == "hook_require" or k == "warning" or k == "error") then
    return function() end
  end
  return nil
end})
function mod:get(k) return SETTINGS[k] end
function mod:set(k, v) SETTINGS[k] = v; SETS[#SETS + 1] = k end
function mod:get_name() return "conductor" end
function mod:is_enabled() return true end
function mod:echo(f, ...) ECHO[#ECHO + 1] = fmt(f, ...) end
function mod:notify(f, ...) NOTIFY[#NOTIFY + 1] = fmt(f, ...) end
function mod:info(f, ...) INFO[#INFO + 1] = fmt(f, ...) end
function mod:command(name, desc, fn) COMMANDS[name] = fn end
function mod:register_hud_element(def)
  for _, d in ipairs(REGISTERED) do if d.class_name == def.class_name then error("already exists") end end
  REGISTERED[#REGISTERED + 1] = def
end
function mod:localize(k) return k end
function mod:get_readable_name() return 'Conductor' end
function mod:get_description() return 'd' end
function mod:get_metadata() return 'x' end
function mod:get_internal_data() return true end
function mod:io_dofile(path)
  local f = assert(loadfile(MODDIR .. "/" .. path:match("([^/]+)$") .. ".lua"))
  return f()
end

DMF = {
  options_widgets_data = {},
  remove_injected_hud_elements = function(m) REMOVED[#REMOVED + 1] = #REGISTERED; REGISTERED = {} end,
  add_mod_keybind = function() end,
  initialize_mod_localization = function() end,
  initialize_mod_options = function(m, options)
    local arr = {{mod_name = "conductor"}}
    local function walk(ws) for _, w in ipairs(ws) do arr[#arr + 1] = w; if w.sub_widgets then walk(w.sub_widgets) end end end
    walk(options.widgets)
    table.insert(DMF.options_widgets_data, arr)
  end,
}
function get_mod(name) if name == "DMF" then return DMF end return mod end

Mods = {lua = {io = io, os = os}, file = {dofile = function() end}}
Managers = {
  ui = {view_active = function(_, n) return OPEN_VIEW end, view_instance = function(_, n) return VIEW end},
}
require = function() return STUB end
Utf8 = {string_length = function(s) return #s end}
setmetatable(_G, {__index = function(t, k) return STUB end})
'''


def runtime(tmp, mod_dir, settings=None):
    os.environ["TEMP"] = str(tmp)
    os.environ["TMP"] = str(tmp)
    lua = lupa.LuaRuntime()
    lua.execute(PRELUDE)
    lua.globals().MODDIR = mod_dir.replace("\\", "/")
    for k, v in (settings or {}).items():
        lua.globals().SETTINGS[k] = v
    return lua


def load(lua, mod_dir, name):
    path = os.path.join(mod_dir, name).replace("\\", "/")
    return lua.eval("function(p) local f, e = loadfile(p) if not f then error(e) end return f end")(path)


def lst(t):
    return [t[i] for i in range(1, len(t) + 1)]


def events(tmp):
    p = os.path.join(str(tmp), "conductor_events.jsonl")
    out = []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def status(tmp, title="Song", line2="dv 1", beat=None, fb="0|"):
    import time
    with open(os.path.join(str(tmp), "conductor_status.txt"), "w", encoding="utf-8") as f:
        f.write(f"{title}\n{line2}\n{int(beat or time.time())}\n{fb}\n\n")


def write_dv(tmp, rows):
    with open(os.path.join(str(tmp), "conductor_downvotes.txt"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write("|".join(r) + "\n")


@pytest.fixture(params=DIRS, ids=lambda d: os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d))))) or d)
def mod_dir(request):
    return request.param


def boot(tmp, mod_dir, settings=None):
    lua = runtime(tmp, mod_dir, settings)
    load(lua, mod_dir, "conductor_data.lua")()        # DMF reads the data file before the mod's script
    load(lua, mod_dir, "conductor.lua")()
    return lua


def tick_app(lua):
    lua.execute("MOD.app_tick(1.5)")


def test_all_files_compile(mod_dir):
    lua = lupa.LuaRuntime()
    chk = lua.eval("function(p) local f, e = loadfile(p) return e or 'ok' end")
    for n in ("conductor.lua", "conductor_data.lua", "conductor_localization.lua",
              "HudElementConductorStrip.lua", "HudElementConductorViz.lua", "HudElementConductorProgress.lua"):
        assert chk(os.path.join(mod_dir, n).replace("\\", "/")) == "ok", n


def test_no_rating_code_left(mod_dir):
    import re
    for n in ("conductor.lua", "conductor_data.lua", "conductor_localization.lua"):
        text = open(os.path.join(mod_dir, n), encoding="utf-8").read()
        assert '"rate"' not in text and "rate_change" not in text and "rate_timing" not in text, n
        assert not re.search(r'setting_id\s*=\s*"(thumbs_|change_|timing_|ai_strip|visualiser)', text), n
        assert "stems" not in text.lower() or n == "conductor.lua", n


def test_data_file_without_downvotes(tmp_path, mod_dir):
    lua = runtime(tmp_path, mod_dir)
    data = load(lua, mod_dir, "conductor_data.lua")()
    ws = lst(data.options.widgets)
    ids = [w.setting_id for w in ws]
    assert "show_hud" in ids and "toggle_hud" in ids and "downvote_song" in ids
    assert "downvoted_songs" not in ids                         # no rows: no section
    hud = ws[ids.index("show_hud")]
    assert hud.type == "checkbox" and hud.default_value is False
    for k in ("downvote_song", "toggle_hud"):
        w = ws[ids.index(k)]
        assert w.type == "keybind" and len(lst(w.default_value)) == 0     # unbound by default
    assert not [i for i in ids if i in ("thumbs_up", "thumbs_down", "change_up", "change_down", "timing_up", "timing_down", "ai_strip", "visualiser")]


def test_data_file_with_downvotes(tmp_path, mod_dir):
    write_dv(tmp_path, [("a1b2c3d4", "Dark 100%", "CABLE - Cruel"), ("a1b2c3d5", "Dark 100%", "50% off"),
                        ("a1b2c3d4", "Dark 100%", "duplicate id"), ("zzzz", "x", "bad row"),
                        ("00000001", "A B", "x"), ("00000002", "A_B", "y")])
    lua = runtime(tmp_path, mod_dir)
    data = load(lua, mod_dir, "conductor_data.lua")()
    ws = lst(data.options.widgets)
    grp = ws[-1]
    assert grp.setting_id == "downvoted_songs" and grp.type == "group"
    pls = lst(grp.sub_widgets)
    assert [p.title for p in pls] == ["Dark 100% (2)", "A B (1)", "A_B (1)"]
    assert len({p.setting_id for p in pls}) == 3                        # "A B" and "A_B" do not collide
    songs = lst(pls[0].sub_widgets)
    assert [s.title for s in songs] == ["CABLE - Cruel", "50% off"]
    s = songs[0]
    assert s.type == "button" and s.button_text == "X" and s.function_name == "undownvote_a1b2c3d4"
    assert s.localize is False and pls[0].default_value is False


def test_data_file_never_throws_on_garbage(tmp_path, mod_dir):
    with open(os.path.join(str(tmp_path), "conductor_downvotes.txt"), "wb") as f:
        f.write(b"\xff\xfe|||\n\x00\n|a|b\nabcdef12||x\n")
    lua = runtime(tmp_path, mod_dir)
    data = load(lua, mod_dir, "conductor_data.lua")()
    assert data.options.widgets is not None


@pytest.mark.skipif(not os.environ.get("CONDUCTOR_DMF_OPTIONS"), reason="no DMF options.lua given")
def test_widgets_pass_real_dmf_validation(tmp_path, mod_dir):
    write_dv(tmp_path, [("a1b2c3d4", "Dark 100%", "CABLE - Cruel")])
    lua = runtime(tmp_path, mod_dir)
    dmf = open(os.environ["CONDUCTOR_DMF_OPTIONS"], encoding="utf-8").read()
    lua.execute("""
      dmf = DMF
      dmf.throw_error = function(f, ...) error(string.format(f, ...)) end
      dmf.dump = function() end
      dmf.get = function() return {} end
      dmf.quick_localize = function() return nil end
      dmf.set = function() end
      dmf.mod_has_settings = function() return false end
      dmf.add_mod_keybind = function() end
      dmf.local_keys_to_keywatch_result = function() return nil end
      dmf.options_widgets_data = nil
    """)
    lua.globals().DMF_SRC = dmf
    lua.execute("""
      local f = loadstring(DMF_SRC, 'options')
      local env = setmetatable({}, {__index = _G})
      env.get_mod = function() return DMF end
      env.dmf = DMF
      setfenv(f, env)
      local d = select(1, f(DMF))
    """)
    data = load(lua, mod_dir, "conductor_data.lua")()
    lua.globals().DATA = data
    lua.execute("MOD.get = MOD.get; DMF.initialize_mod_options(MOD, DATA.options)")


def test_load_and_idle_defaults(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    g = lua.globals()
    assert lua.eval("MOD.downvote_song ~= nil and MOD.toggle_hud ~= nil and MOD.thumbs_up == nil and MOD.rate_change == nil")
    assert lua.eval("SETTINGS.show_hud") in (None, False)


def test_downvote_emits_event_or_nothing_playing(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    lua.execute("MOD.downvote_song()")                      # no status file: the app is not up
    assert lst(lua.eval("ECHO"))[-1] == "[Conductor] Nothing is playing, so there is nothing to downvote."
    assert not [e for e in events(tmp_path) if e.get("k") == "user"]
    status(tmp_path, "Song", "dv 1")
    tick_app(lua)
    lua.execute("MOD.downvote_song()")
    ev = [e for e in events(tmp_path) if e.get("k") == "user"]
    assert ev and ev[-1]["action"] == "downvote"
    status(tmp_path, "Song", "idle")                        # idle app = nothing to downvote
    tick_app(lua)
    n = len(lst(lua.eval("ECHO")))
    lua.execute("MOD.downvote_song()")
    assert len(lst(lua.eval("ECHO"))) == n + 1


def test_undownvote_emits_its_id_and_hides_row(tmp_path, mod_dir):
    write_dv(tmp_path, [("a1b2c3d4", "Dark", "Song One"), ("a1b2c3d5", "Dark", "Song Two")])
    lua = boot(tmp_path, mod_dir)
    status(tmp_path, "Song", "dv 1")
    tick_app(lua)
    lua.execute("""
      local tpl = {setting_id = 'dv_song_a1b2c3d4'}
      TEMPLATES = {[7] = tpl, [8] = {setting_id = 'dv_song_a1b2c3d5'}}
      VIEW = {_options_templates = {dynamic_widget_sets = {conductor = {templates = TEMPLATES}}}}
      TPL = tpl
    """)
    lua.execute("MOD.undownvote_a1b2c3d4()")
    ev = [e for e in events(tmp_path) if e.get("k") == "user"]
    assert ev[-1] == dict(ev[-1], action="undownvote", id="a1b2c3d4")
    assert lua.eval("TPL.hidden") is True and lua.eval("TEMPLATES[7]") is None and lua.eval("TEMPLATES[8] ~= nil")
    assert lua.eval("VIEW._dynamic_options_changed_entry == TPL")


def test_undownvote_when_app_not_running(tmp_path, mod_dir):
    write_dv(tmp_path, [("a1b2c3d4", "Dark", "Song One")])
    lua = boot(tmp_path, mod_dir)
    lua.execute("MOD.undownvote_a1b2c3d4()")
    assert "isn't running" in lst(lua.eval("NOTIFY"))[-1]
    assert not [e for e in events(tmp_path) if e.get("action") == "undownvote"]


def test_feedback_with_percent_in_title_and_options_open(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    status(tmp_path, "Song", "dv 1", fb="5|old")
    lua.execute("MOD.watch_feedback(4.0)")                  # baselines on id 5
    status(tmp_path, "Song", "dv 1", fb='6|"50% off" has been downvoted and will no longer be played.')
    lua.execute("OPEN_VIEW = true; MOD.feedback_tick(0.2)")
    assert lst(lua.eval("ECHO"))[-1] == '[Conductor] "50% off" has been downvoted and will no longer be played.'
    assert 'Conductor: "50% off"' in lst(lua.eval("NOTIFY"))[-1]


def test_volume_carries_hud_and_no_rate(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    lua.execute("SETTINGS.show_hud = true; MOD.on_setting_changed('show_hud')")
    vols = [e for e in events(tmp_path) if e.get("k") == "volume"]
    assert vols and vols[-1]["hud"] is True
    lua.execute("SETTINGS.show_hud = false; MOD.on_setting_changed('show_hud')")
    vols = [e for e in events(tmp_path) if e.get("k") == "volume"]
    assert vols[-1]["hud"] is False
    assert not [e for e in events(tmp_path) if e.get("action") in ("rate", "rate_change", "rate_timing")]


def test_hud_refresh_removes_before_registering_and_validation(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    reg = lst(lua.eval("REGISTERED"))
    assert sorted(r.class_name for r in reg) == ["HudElementConductorProgress", "HudElementConductorStrip", "HudElementConductorViz"]
    assert all(r.validation_function() is False for r in reg)                 # show_hud unset = off, all three
    lua.execute("MOD.refresh_hud()")                                          # a second refresh must not throw "already exists"
    assert len(lst(lua.eval("REGISTERED"))) == 3 and lua.eval("#REMOVED") >= 2
    lua.execute("SETTINGS.show_hud = true")
    assert all(r.validation_function() is True for r in lst(lua.eval("REGISTERED")))
    lua.execute("SETTINGS.show_hud = false; MOD.toggle_hud()")                # toggles and saves
    assert lua.eval("SETTINGS.show_hud") is True


def test_dv_setting_changes_ignored_and_nil_ok(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    n = len(events(tmp_path))
    lua.execute("MOD.on_setting_changed('dv_open_deadbeef')")
    assert len(events(tmp_path)) == n
    lua.execute("MOD.on_setting_changed(nil)")                                # on_enabled calls it with nil


def test_rebuild_options_swaps_slot_and_defines_functions(tmp_path, mod_dir):
    lua = boot(tmp_path, mod_dir)
    lua.execute("DMF.options_widgets_data = {{{mod_name = 'other'}}, {{mod_name = 'conductor', old = true}}, {{mod_name = 'z'}}}")
    write_dv(tmp_path, [("a1b2c3d4", "Dark", "Song One")])
    status(tmp_path, "Song", "dv 77")
    tick_app(lua)                                                             # the stamp changed: the list is re-read
    assert lua.eval("MOD.undownvote_a1b2c3d4 ~= nil")
    assert lua.eval("#DMF.options_widgets_data") == 3
    assert lua.eval("DMF.options_widgets_data[2][1].old") is None             # replaced in this mod's slot
    assert lua.eval("DMF.options_widgets_data[2][1].mod_name") == "conductor"
    write_dv(tmp_path, [])
    status(tmp_path, "Song", "dv 78")
    tick_app(lua)
    assert lua.eval("MOD.undownvote_a1b2c3d4") is None                        # stale function cleared
