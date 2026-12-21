"""Record missions in OBS automatically (opt-in: config "obs_record": true).

Starts an OBS recording when a mission begins and stops it once the game has been out of the mission
for a while. While recording, only Darktide's own audio is captured: the music (and desktop audio and
the mic) is muted in the recording but not for the player, so the review can lay any music over it.
Each recording is noted in recordings/obs.jsonl with its wall-clock start/stop for lining up with the
mission's telemetry.

Talks to OBS over obs-websocket (OBS 28+); port and password come from OBS's own global.ini unless set
in config ("obs_port", "obs_password"). Every call runs on a worker thread so the music loop never waits.
"""
from __future__ import annotations

import configparser
import json
import os
import queue
import threading
import time

GAME_SOURCE = "Conductor: game audio"
MUSIC_SOURCE = "Darktide + Conductor"   # 2026-12-15 user: record the game WITH the music (config "obs_with_music")
STOP_AFTER_S = 20.0           # out of the mission this long -> stop (cinematics/loading blips don't)


def _obs_settings(cfg: dict):
    port, pw = cfg.get("obs_port"), cfg.get("obs_password")
    if port is None or pw is None:
        c = configparser.ConfigParser(strict=False, interpolation=None)
        try:
            c.read(os.path.expandvars(r"%APPDATA%\obs-studio\global.ini"), encoding="utf-8-sig")
            s = c["OBSWebSocket"]
            port = port if port is not None else int(s.get("ServerPort", 4455))
            pw = pw if pw is not None else (s.get("ServerPassword", "") if s.get("AuthRequired", "true").lower() == "true" else "")
        except Exception:
            port, pw = port or 4455, pw or ""
    return int(port), pw


class MissionRecorder:
    def __init__(self, cfg: dict, log_dir: str, game_exe: str = "Darktide.exe"):
        self.cfg, self.game_exe = cfg, game_exe
        # with music: the app stays in Darktide's process tree, so one capture of Darktide.exe has both (no double capture)
        self.with_music = bool(cfg.get("obs_with_music"))
        self.src = MUSIC_SOURCE if self.with_music else GAME_SOURCE
        self.log_path = os.path.join(log_dir, "obs.jsonl")
        os.makedirs(log_dir, exist_ok=True)
        self.recording = False
        self.out_since = None
        self.muted_before = {}
        self.started = None
        self.retry_at = 0.0
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    # -- main loop side (never blocks) --
    def tick(self, now: float, game_state, zone=None, game_t=None) -> None:
        # 2026-12-05: the game clock at the video's first frame, so review sets line up on their own (videos.json).
        # wall - game_t as events arrive; the smallest is the one with the least delay.
        if game_t is not None and game_t != getattr(self, "_gt", None):
            self._gt = game_t
            off = time.time() - float(game_t)
            if self.recording and (getattr(self, "_off", None) is None or off < self._off):
                self._off = off
        in_mission = game_state in ("mission", "cinematic") and zone != "hub"   # the Mourningstar reports as a mission
        if in_mission:
            self.out_since = None
            if not self.recording and game_state == "mission" and time.time() >= self.retry_at:
                self.recording = True
                self.q.put("start")
        elif self.recording:
            if self.out_since is None:
                self.out_since = now
            elif now - self.out_since >= STOP_AFTER_S:
                self.recording = False
                self.q.put("stop")

    def close(self) -> None:
        if self.recording:
            self.recording = False
            self.q.put("stop")
            self.q.put(None)
            self.q.join()

    def _state_path(self):
        return os.path.join(os.path.dirname(self.log_path), "obs_active.json")

    def _save_state(self, clear=False):
        try:
            if clear:
                os.remove(self._state_path())
            else:
                json.dump({"start": self.started, "muted_before": self.muted_before}, open(self._state_path(), "w"))
        except OSError:
            pass

    def _load_state(self):
        try:
            return json.load(open(self._state_path()))
        except Exception:
            return None

    # -- worker --
    def _client(self):
        import obsws_python as obs
        port, pw = _obs_settings(self.cfg)
        return obs.ReqClient(host="localhost", port=port, password=pw, timeout=5)

    def _worker(self):
        while True:
            job = self.q.get()
            try:
                if job == "start":
                    self._start()
                elif job == "stop":
                    self._stop()
            except Exception as e:
                print(f"♪ obs: {job} failed: {e}", flush=True)
                if job == "start" and self.started is None:
                    self.recording = False
                    self.retry_at = time.time() + 60     # OBS closed? try again in a minute
            finally:
                self.q.task_done()
            if job is None:
                return

    def _start(self):
        cl = self._client()
        if cl.get_record_status().output_active:
            st = self._load_state()
            if st and not cl.get_input_mute(self.src).input_muted:         # ours, from before an app restart
                self.muted_before, self.started = st["muted_before"], st["start"]
                print("♪ obs: carrying on with the recording started before the restart", flush=True)
            else:
                print("♪ obs: already recording; leaving it alone", flush=True)
                self.started = None
            return
        scene = cl.get_current_program_scene().current_program_scene_name
        names = {i["inputName"]: i["inputKind"] for i in cl.get_input_list().inputs}
        if self.src not in names:
            cl.create_input(scene, self.src, "wasapi_process_output_capture",
                            {"window": f"Darktide::{self.game_exe}", "priority": 2}, True)
        self.muted_before = {}
        for n, k in names.items():                       # everything else that hears the music would double it
            if n != self.src and k in ("wasapi_output_capture", "wasapi_input_capture", "wasapi_process_output_capture"):
                self.muted_before[n] = cl.get_input_mute(n).input_muted
                cl.set_input_mute(n, True)
        cl.set_input_mute(self.src, False)
        cl.start_record()
        self.started = time.time()
        self._save_state()
        print("♪ obs: recording the mission" + (" (game + music)" if self.with_music else " (game audio only)"), flush=True)

    def _stop(self):
        if self.started is None:
            return
        cl = self._client()
        path = None
        if cl.get_record_status().output_active:
            path = cl.stop_record().output_path
        end = time.time()
        if not self.with_music:
            cl.set_input_mute(self.src, True)
        for n, was in self.muted_before.items():
            try:
                cl.set_input_mute(n, was)
            except Exception:
                pass
        off = getattr(self, "_off", None)          # game clock at frame 0 (tick); None = no events seen
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"file": path, "start": round(self.started, 3), "end": round(end, 3),
                                "audio": "game + music" if self.with_music else "game only",
                                "vt0": None if off is None else round(self.started - off, 2)}) + "\n")
        self._off = None
        self._save_state(clear=True)
        print(f"♪ obs: recording saved ({(end - self.started) / 60:.0f} min): {path}", flush=True)
        self.started = None
