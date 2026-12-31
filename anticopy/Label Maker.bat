@echo off
cd /d "%~dp0"
python label_maker.py
if errorlevel 1 pause
