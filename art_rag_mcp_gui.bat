@echo off
title Art RAG — GUI + MCP HTTP (port 8765)
cd /d "%~dp0"
set PYTHONUTF8=1
echo ============================================================
echo   Art RAG — GUI + Serveur MCP HTTP (port 8765)
echo   Lancer Goose après ce script pour utiliser les outils RAG.
echo ============================================================
echo.
".\venv\Scripts\python.exe" art_rag.py gui --mcp-port 8765
echo.
echo [Termine] Fermez cette fenetre pour arreter le serveur MCP.
pause
