@echo off
rem Conductor standalone (no game): buttons for Calm / Tension / Fight / Horde / Boss + Pause.
rem Opens the control page by itself once it's up (--no-browser: don't).
rem Add --lan below to control it from a phone/tablet on your network.
cd /d "%~dp0"
python -m conductor standalone %*
if errorlevel 1 pause
