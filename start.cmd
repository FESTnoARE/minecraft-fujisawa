@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\server.ps1" start %*
