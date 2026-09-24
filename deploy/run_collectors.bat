@echo off
rem Task Scheduler wrapper for the collector fleet (deploy\run_collectors.bat)
rem Anchors to the repo root relative to this file, so "Start in" mistakes
rem cannot break it; appends all output to logs\collector.log.

cd /d "%~dp0.."
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
python collectors\run_all.py >> logs\collector.log 2>&1
