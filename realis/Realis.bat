@echo off
rem Realis sitesini acar. Cift tiklayin.
chcp 65001 >nul
title Realis
cd /d "%~dp0.."
set PYTHONUTF8=1
if not exist "realis\.venv\Scripts\python.exe" (
  echo Kurulum eksik. realis\README.md dosyasindaki "Kurulum" bolumune bakin.
  pause
  exit /b 1
)
"realis\.venv\Scripts\python.exe" -m realis.sunucu %*
if errorlevel 1 pause
