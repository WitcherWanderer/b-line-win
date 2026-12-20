@echo off
setlocal
rem Qwen4-35B-A3B on one Intel Arc Pro B70, native Windows. OpenAI-compatible: http://127.0.0.1:8084/v1
rem Set the two model folders, then run this file. Ctrl+C or close the window to stop.
set MODEL=C:\Models\Qwen4-35B-A3B-B-Line-int4
set DRAFTER=C:\Models\Qwen4-35B-A3B-Dflash2

chcp 65001 >nul
title B-Line (Windows)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" -Model "%MODEL%" -Drafter "%DRAFTER%" -Port 8084 -ImageMinTokens 1024 -ImageMaxTokens 4096
pause
