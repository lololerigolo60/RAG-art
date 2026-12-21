# Art RAG — system map

> **Placeholder.** This file is a stub so the agreement check has something to compare against.
> Task 3 of `docs/superpowers/plans/2026-12-21-system-map.md` replaces it with the full 15-section
> document. The interactive page is `docs/system-map.html`.

Describes commit `e335f36` plus the current working tree. Git history is read from `origin/main`.

Run `node docs/tools/update-map-history.js --check-only` after any change to the code or to the map.

## Boxes

| id | column | label | files |
|----|--------|-------|-------|
| entry-run-bat | startup | run.bat | run.bat |
| entry-mcp-gui-bat | startup | art_rag_mcp_gui.bat | art_rag_mcp_gui.bat |
| cli-main | startup | main() / build_arg_parser() | art_rag.py |
| config-store | startup | Settings file and schema | art_rag_config.json, art_rag.py |
| ingest-pipeline | inputs | Ingestion pipeline | art_rag.py |
| autotag | inputs | Auto-tagging | art_rag.py |
| vision-analysis | inputs | Artwork image analysis | art_rag.py |
| web-ingest | inputs | Web ingest | art_rag.py |
| gui-shell | screens | GUI shell | art_rag.py |
| tab-documents | screens | Documents tab | art_rag.py |
| tab-library | screens | Library tab | art_rag.py |
| tab-analysis | screens | Artwork Analysis tab | art_rag.py |
| tab-chat | screens | Chat tab | art_rag.py |
| tab-websearch | screens | Web Search tab | art_rag.py |
| tab-agent | screens | Agent tab | art_rag.py |
| tab-settings | screens | Settings tab | art_rag.py |
| search-engine | actions | Retrieval | art_rag.py |
| chat-engine | actions | Answer generation | art_rag.py |
| image-prompt | actions | Image prompt writer | art_rag.py |
| external-apis | actions | External web APIs | art_rag.py |
| threading-queues | background | Worker threads and queues | art_rag.py |
| mcp-server | background | MCP server | art_rag_mcp.py |
| mcp-stdio | background | MCP stdio transport | art_rag_mcp.py |
| mcp-http | background | MCP HTTP transport | art_rag_mcp.py |
| requirements-txt | ops | requirements.txt | requirements.txt |
| scratch-templates | ops | templates/ scratch scripts | templates/search_final.py, templates/download_popart.py |
| map-itself | ops | This map | docs/SYSTEM_MAP.md, docs/system-map.html, docs/tools/update-map-history.js |
| sqlite-store | data | SQLite database | art_rag.py, art_rag.db |
| chroma-store | data | ChromaDB vector store | art_rag.py, chroma_store |
| ollama-backend | data | Ollama backend | art_rag.py |
| lmstudio-backend | data | LM Studio backend | art_rag.py |
| document-store | data | documents/ and images/ | documents, images |

## Issue register

| ID | Severity | Description | Location | Status | Reproduced | Fixed in |
|----|----------|-------------|----------|--------|------------|----------|
| ISS-001 | high | requirements.txt lists two packages but the application imports at least nine third-party ones. Installing from it alone gives a broken environment. | requirements.txt:1 | open | no | — |
| ISS-002 | low | google-cloud-vision is declared but never imported; vision goes through the local Ollama model. | requirements.txt:1 | open | no | — |
| ISS-003 | high | MCP HTTP server exposes four write tools with no auth unless ART_RAG_MCP_TOKEN is set. | art_rag_mcp.py:789 | open | no | — |
| ISS-004 | medium | run.bat has diverged from origin/main by one line; a fresh clone installs seven of eight dependencies. | run.bat:71 | open | yes | — |
| ISS-005 | medium | Five files the app needs have never been pushed; the public art_rag.py is 4,947 lines against 7,267 locally. | art_rag_mcp.py:1 | open | yes | — |
| ISS-006 | low | templates/ holds 24 dead one-off scripts that read as part of the codebase. | templates/search_final.py:1 | open | no | — |
| ISS-007 | low | _BearerAuth compares tokens with `!=` instead of a constant-time compare. | art_rag_mcp.py:770 | open | no | — |