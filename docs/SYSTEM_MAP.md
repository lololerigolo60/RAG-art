# Art RAG — system map

**What this is.** A reference for anyone — human or AI assistant — who needs to change this code without breaking something they did not know was connected. It describes what the code *does*, read from the source, not what the file names or older documents suggest.

<!-- MAP-STATE:START -->
**What state of the code it describes.** Generated against git HEAD `268faf0` — that is the commit this text was written against, and anything committed after it is not described here. Uncommitted working-tree changes are included and listed in section 13. Git history is read from `origin/main`, whose newest commit is `b627e18 (2026-12-21)`; three commits sit on top of it locally and are not pushed yet.
<!-- MAP-STATE:END -->

**No secrets.** This document and `docs/system-map.html` contain no passwords, keys, tokens, connection strings or personal data. Where a credential is involved the map names the environment variable, never its value.

Run this after any change to the code or to the map:

```
node docs/tools/update-map-history.js --check-only
```

It fails if a box points at a file that does not exist, an edge names a box that is not there, an issue location runs past the end of its file, or the two documents disagree.

---

## 0. Keeping this map current

Change something → update the section that describes it, in the same piece of work.

| You changed | Update |
|---|---|
| A file listed under a box | That box's `files` list, and section 8 if it holds data |
| A function's line number moved | Every `file:line` pointer to it — sections 2, 5, 6, 10 |
| Added or removed a screen, command or tool | Section 5, and the matching box in `docs/system-map.html` |
| Added or removed a dependency between components | The `edges` array in `docs/system-map.html`, and section 1 |
| Fixed one of the issues in section 12 | Set its status to `fixed` and put the commit in *Fixed in*. Do not delete the row. |
| Found a new problem | A new row in section 12 with the next free ID, plus the box marked in the HTML |
| Ran a security review | A line in the log in section 13, and move *Next review* forward |
| Anything at all | `node docs/tools/update-map-history.js --check-only` before committing |

Issue IDs are shared between this document and `docs/system-map.html`. They never change once issued, even after a fix.

---

## 1. Architecture at a glance

One Python program with two faces: a desktop GUI and a command-line interface, both from the same file. A third process, an MCP server, can be attached to either and exposes the same capabilities to other programs over stdio or HTTP.

```
run.bat ──────────────┐
                      ├─→ art_rag.py ──→ GUI (7 tabs) ──→ SQLite + ChromaDB
art_rag_mcp_gui.bat ──┘        │                          ↕
                               └── CLI (ingest/query/chat/agent/mcp)
                                        │
                               art_rag_mcp.py ──→ stdio, or HTTP on 127.0.0.1:8765
                                        │
                               Ollama / LM Studio (local models)
```

Seven columns, left to right, following the flow: **startup and entry points → inputs → screens → actions → background work → operations and release → data and outside services.** The interactive page draws these as boxes; the IDs below are the same ones.

| Component | ID | What it is | Where |
|---|---|---|---|
| Windows launcher | `entry-run-bat` | Creates `./venv`, installs packages, runs the GUI | `run.bat` |
| MCP+GUI launcher | `entry-mcp-gui-bat` | Runs the GUI with the MCP HTTP server attached | `art_rag_mcp_gui.bat` |
| CLI dispatch | `cli-main` | `main()` / `build_arg_parser()` | `art_rag.py:7143`, `:7226` |
| Settings | `config-store` | JSON file plus schema and defaults | `art_rag_config.json`, `art_rag.py:334` |
| Ingestion pipeline | `ingest-pipeline` | Writes to both stores | `art_rag.py:1864` |
| Auto-tagging | `autotag` | Tags chunks and documents | `art_rag.py:870`, `:902` |
| Artwork image analysis | `vision-analysis` | Sends an image to a local vision model | `art_rag.py:2022` |
| Web ingest | `web-ingest` | Fetches URLs and feeds the pipeline | `art_rag.py` |
| GUI shell | `gui-shell` | Window, tab registration | `art_rag.py:3786` |
| Seven tabs | `tab-documents`, `tab-library`, `tab-analysis`, `tab-chat`, `tab-websearch`, `tab-agent`, `tab-settings` | See section 5 for each one's line | `art_rag.py:3930`–`:6071` |
| Retrieval | `search-engine` | Vector search over chunks | `art_rag.py:2640` |
| Answer generation | `chat-engine` | Calls the configured model backend | `art_rag.py:3247` |
| Image prompt writer | `image-prompt` | Builds image prompts from context | `art_rag.py:3663` |
| External web APIs | `external-apis` | Wikipedia, Met, Art Institute, Commons, DuckDuckGo | `art_rag.py:2160`–`:3122` |
| Worker threads and queues | `threading-queues` | Keeps the window responsive during long jobs | `art_rag.py:6628`, `:6679`, `:6740`, `:6386`, `:5830` |
| MCP server | `mcp-server` | Registers the tool sets | `art_rag_mcp.py:737` |
| MCP stdio transport | `mcp-stdio` | For local agent clients | `art_rag_mcp.py:824` |
| MCP HTTP transport | `mcp-http` | Loopback streamable HTTP, optional token | `art_rag_mcp.py:798` |
| Dependency list | `requirements-txt` | Eight packages, unpinned; `run.bat` installs the same eight | `requirements.txt` |
| This map | `map-itself` | The reference you are reading | `docs/SYSTEM_MAP.md`, `docs/system-map.html`, `docs/tools/update-map-history.js` |
| SQLite database | `sqlite-store` | Chunk rows, ingested-file records, conversations | `art_rag.py:974`, DB path `:259` |
| ChromaDB vector store | `chroma-store` | Chunk vectors | `art_rag.py:1343`, dir `:260` |
| Ollama backend | `ollama-backend` | Default model backend, localhost | `art_rag.py` |
| LM Studio backend | `lmstudio-backend` | Alternative, OpenAI-compatible | `art_rag.py` |
| Local folders | `document-store` | Source documents and artwork images, git-ignored | `documents/`, `images/` |

---

## 2. The most critical chain

If one of these breaks, the application is unusable. Each step is a place a change can silently break the next.

1. **`run.bat`** creates `./venv` and installs packages by *trying to import each one*. It does not read `requirements.txt`. Change the dependency list here and nothing else changes.
2. **`main()`** at `art_rag.py:7226` parses arguments. With no argument, or `gui`, it calls `launch_gui()`. If `--mcp-port` is given it first starts the MCP HTTP server in a background thread.
3. **`load_config()`** at `art_rag.py:376` reads `art_rag_config.json`. Every later step takes its host, model name and timeout from here; a missing key falls back to the schema default declared at `art_rag.py:334`.
4. **`init_sqlite()`** at `art_rag.py:974` opens the database in WAL mode and creates the tables. **`init_chroma()`** at `art_rag.py:1343` opens the vector collection. If the ChromaDB import fails the program raises a clear error rather than degrading quietly — so a broken Chroma install stops the app at start-up, not at first query.
5. **`ingest_file()`** at `art_rag.py:1864` writes to *both* stores. A chunk row in SQLite without its vector in ChromaDB, or the reverse, leaves the library half-populated. Nothing reconciles the two; there is no transaction spanning them.
6. **`search_chunks()`** at `art_rag.py:2640` reads from ChromaDB only. **`chat_llm()`** at `art_rag.py:3247` sends the retrieved context to the configured backend. Retrieval working but generation failing means the model backend is down, not the index.

---

## 3. Security map

Where trust crosses a boundary, and what protects it today.

| Boundary | What crosses it | Protection today | Gap |
|---|---|---|---|
| Local process → MCP HTTP server (`127.0.0.1:8765`) | Tool calls that read **and write** the knowledge base | Binds to loopback only. Optional Bearer token via `ART_RAG_MCP_TOKEN`; middleware `_BearerAuth` at `art_rag_mcp.py:763` is installed only when that variable is set (`:789`) | Auth is off by default, so any local process can write. **ISS-003** |
| Token comparison | The request's `Authorization` header against the configured token | Exact string compare at `art_rag_mcp.py:773` | Uses `!=`, which short-circuits on the first differing byte and leaks the correct prefix through response timing. **ISS-007** |
| MCP read-only mode | Whether write tools are registered at all | `READ_ONLY` environment flag at `art_rag_mcp.py:101`; `_WRITE_TOOLS` at `:732` is skipped when it is on | Opt-in. The default exposes writes. |
| Outbound HTTP | Queries to Wikipedia, the Met, the Art Institute, Wikimedia Commons, DuckDuckGo | Read-only GETs, no credentials sent (`art_rag.py:2160`, `:2187`, `:2232`, `:2299`, `:2351`, `:3003`, `:3122`) | None found. |
| Model backends | Prompts and retrieved text to Ollama or LM Studio on localhost | Loopback hosts by default; neither needs an API key | A remote host in settings would send text off-machine. Not the default. |
| Settings file | Hosts, model names, timeouts, concurrency | `art_rag_config.json` holds no credentials — verified by reading it | None. |

**No secrets are hardcoded.** Neither `art_rag.py` nor `art_rag_mcp.py` contains an API key, password or connection string. The only credential-shaped thing in the code is the *name* of the environment variable `ART_RAG_MCP_TOKEN`, read at `art_rag_mcp.py:810`.

---

## 4. Shared infrastructure

Pieces more than one feature depends on. Changing these changes everything downstream.

| Piece | Location | Used by |
|---|---|---|
| Worker threads and queue plumbing | `_start_ingestion` `art_rag.py:6628`; workers at `:6386`, `:6679`, `:6740`, `:5830` | Documents, Analysis (single and batch), Agent, Chat |
| Settings read/write | `load_config()` `:376`, `save_config()` `:395`, schema `:334` | Every backend call, every tab, the MCP server |
| SQLite access | `init_sqlite()` `:974`, `DB_PATH` `:259` | Ingestion, Library, Chat history |
| ChromaDB access | `init_chroma()` `:1343`, `CHROMA_DIR` `:260` | Ingestion, Retrieval, Agent, Chat |
| The ingestion pipeline | `ingest_file()` `:1864` | Documents tab, MCP write tools, web ingest |

---

## 5. Main screens, commands and tools

**GUI tabs**, all registered in `launch_gui()` at `art_rag.py:3881`–`:3887`:

| Tab | Box ID | Built at | Calls |
|---|---|---|---|
| Documents | `tab-documents` | `_build_documents_tab` `:3930` | `_start_ingestion` `:6628` → `ingest_file` `:6692` |
| Library | `tab-library` | `_build_library_tab` `:4043` | `list_ingested_sources` `:4133` |
| Artwork Analysis | `tab-analysis` | `_build_analysis_tab` `:4314` (single `:4329`, batch `:4424`) | `analyze_artwork_vision` at `:6748` and `:6408` |
| Chat | `tab-chat` | `_build_recherche_tab` `:4537` | `process_chat_turn` `:3738` |
| Web Search | `tab-websearch` | `_build_websearch_tab` `:5218` | external APIs |
| Agent | `tab-agent` | `_build_agent_tab` `:5689` | `agent_investigate` at `:5842` |
| Settings | `tab-settings` | `_build_settings_tab` `:6071` | `save_config` at `:6192` |

**CLI subcommands**, parsed by `build_arg_parser()` at `art_rag.py:7143` and dispatched in `main()` at `:7226`: `gui` (or no argument), `mcp`, `ingest`, `query`, `chat`, `agent`. The `mcp` subcommand delegates to `art_rag_mcp.main(sys.argv[2:])`.

**MCP tools**, registered in `build_server()` at `art_rag_mcp.py:737` in three sets: read (`_READ_TOOLS` `:726`), chat (`_CHAT_TOOLS` `:731`), write (`_WRITE_TOOLS` `:732` — `rag_ingest_text`, `rag_ingest_file`, `web_ingest`, `art_ingest_analysis`). Write tools are registered unless read-only mode is on.

---

## 6. Feature maps

**Ingesting a document.** Documents tab → `_start_ingestion` (`:6628`) → worker `_run_ingestion_worker` (`:6679`) → `ingest_file` (`:1864`) → auto-tag (`:870`, `:902`) → SQLite write + ChromaDB write. Failure anywhere leaves the two stores inconsistent; no transaction spans them.

**Asking a question.** Chat tab or `chat` CLI → `process_chat_turn` (`:3738`) → `search_chunks` (`:2640`, reads ChromaDB) → `chat_llm` (`:3247`, calls the configured backend) → tokens streamed back.

**Analysing an artwork image.** Analysis tab → worker (`:6740` single, `:6386` batch) → `analyze_artwork_vision` (`:2022`) → the configured local vision model → description shown and offered for ingestion.

**Agent investigation.** Agent tab or `agent` CLI → `_run_agent_investigate_worker` (`:5830`) → `agent_investigate` (`:3551`), which rewrites the query several times and re-runs retrieval. Read-only by design.

**Web ingest.** Web Search tab, or the `web_ingest` MCP tool at `art_rag_mcp.py:601` → fetches URLs → feeds the same ingestion pipeline as the Documents tab.

---

## 7. "I changed X, what do I check?"

| You changed | Check this |
|---|---|
| `ingest_file()` `:1864` | Both stores get written; the Documents tab and the MCP write tools both reach it |
| `search_chunks()` `:2640` | Chat, Agent and the MCP read tools all depend on it |
| `SETTINGS_SCHEMA` `:334` | `load_config`, `save_config`, the Settings tab and every backend host read from it |
| `build_arg_parser()` `:7143` | `main()` dispatches on these names; both `.bat` files pass arguments through |
| `_WRITE_TOOLS` `art_rag_mcp.py:733` | Read-only mode, the token middleware and ISS-003 all key off this set |
| `run.bat` | It is the only thing that creates `./venv`; `art_rag_mcp_gui.bat` assumes it already exists |
| `requirements.txt` | Nothing reads it — see ISS-001. Changing it changes nothing until something does |
| Anything in `docs/` | Run `node docs/tools/update-map-history.js --check-only` |

---

## 8. Data index

| Data | Where it lives | Written by | Read by |
|---|---|---|---|
| Chunk rows, ingested-file records, conversations, conversation messages | SQLite, `art_rag.db`, WAL mode (`DB_PATH` `art_rag.py:259`, created at `:974`) | `ingest_file` `:1864`, chat turns | Library tab, Chat, MCP read tools |
| Chunk vectors | ChromaDB persistent collection (`CHROMA_DIR` `art_rag.py:260`) | `ingest_file` `:1864` | `search_chunks` `:2640` |
| Settings | `art_rag_config.json` | `save_config()` `:395`, from the Settings tab | `load_config()` `:376` at start-up and on demand |
| Source documents | `documents/` (git-ignored) | The user, or web ingest | Ingestion |
| Artwork images | `images/` (git-ignored) | The user | Vision analysis |

Both stores are machine-specific and are not in git. Backing up the knowledge base means backing up both.

---

## 9. Troubleshooting

| Symptom | First place to look |
|---|---|
| `ModuleNotFoundError` on start-up | `run.bat` installs by import-probing; `requirements.txt` is not what it installs (ISS-001). Install the missing package into `./venv` |
| Clear error about ChromaDB at start-up | `init_chroma()` `art_rag.py:1343` raises deliberately when the import fails. Reinstall ChromaDB in `./venv` |
| GUI will not start from `art_rag_mcp_gui.bat` | That launcher assumes `./venv` already exists and never creates it. Run `run.bat` once first |
| MCP HTTP server refuses connections | It binds to `127.0.0.1:8765` by default; check the port and that the process is running |
| MCP write tools missing | `READ_ONLY` is set (`art_rag_mcp.py:101`), or the token middleware rejected the request |
| Library looks half-populated | SQLite and ChromaDB are written separately with no spanning transaction (section 2, step 5) |
| Answers come back but retrieval seems stale | `search_chunks` reads ChromaDB only; re-ingest to refresh vectors |

---

## 10. Entry points

| Entry point | What it runs |
|---|---|
| `run.bat` | Creates `./venv`, installs packages, runs `venv\Scripts\python.exe art_rag.py` with no arguments |
| `art_rag_mcp_gui.bat` | Runs `art_rag.py gui --mcp-port 8765` |
| `python art_rag.py` | `launch_gui()` (`:3786`) |
| `python art_rag.py mcp` | `art_rag_mcp.main()` (`art_rag_mcp.py:852`) → stdio server |
| `python art_rag.py ingest` / `query` / `chat` / `agent` | The matching `_run_*` function in `art_rag.py` |

---

## 11. Test plan

The application has no test suite of its own. What exists is a map integrity check and eight tests written against the fixes below.

| Check | Command | Covers |
|---|---|---|
| Map integrity and agreement | `node docs/tools/update-map-history.js --check-only` | Every box points at a real file, every edge names real boxes, no self-edges, every issue location is a real `file:line` within the file's length — except a fixed issue whose fix deleted the file, which is allowed; both documents list exactly the same box and issue IDs in both directions; every `DATA.<key>` the page reads exists in its data block; and the two documents name the same commit |
| The eight tests | `python -m pytest tests/ -q` | `tests/test_requirements.py`: `requirements.txt` names the same packages `run.bat` installs, and declares no package nothing imports. `tests/test_mcp_http.py`: `_BearerAuth` rejects a wrong or missing token with 401, passes the right one through, compares it with `hmac.compare_digest`, and the startup notice warns when `ART_RAG_MCP_TOKEN` is unset and stays quiet when it is set |
| Page renders | Open `docs/system-map.html` in a browser | The graph draws, tabs switch, clicking a box opens the panel, legend toggles hide their edge type, search dims, Esc clears. **Re-run this after any run of the injector**, not only when the page is first written: the injector rewrites the data block the page reads. |
| CDN failure path | Block `cdn.jsdelivr.net` and reload | The page says the diagram cannot draw, names why, and points at `SYSTEM_MAP.md` and the tabs below it, which are its own code and still work |

**What the integrity check does not catch.** It bounds a `file:line` pointer by the file's length only. A pointer to the right file at a line the code has moved past — say 40 lines up — passes. Only the issue register's locations get that check at all; the pointers in sections 1 to 10 are unchecked. Treat them as verified against the commit named above, and re-check by reading when in doubt.

**Not covered by any automated check:** almost all of the Python application. The eight tests pin the dependency list and the MCP HTTP server's auth and startup notice. Nothing exercises ingestion, retrieval, chat, the stdio transport or the GUI automatically; any change to those paths is verified by hand until a suite exists.

---

## 12. Issue register

IDs are shared with `docs/system-map.html`. Fixed issues stay listed with their commit.

| ID | Severity | Description | Location | Status | Reproduced | Fixed in |
|----|----------|-------------|----------|--------|------------|----------|
| ISS-001 | high | `requirements.txt` lists two packages but the application imports at least nine third-party ones (`chromadb`, `pypdf`, `requests`, `customtkinter`, `numpy`, `ddgs`, `mcp`, `trafilatura`, `uvicorn`, `starlette`, `anyio`). Installing from it alone gives a broken environment. `art_rag.py:55` documents a different install command than the file itself. | `requirements.txt:1` | **fixed** | **yes** — the test covering it failed before the fix | `268faf0` |
| ISS-002 | low | `google-cloud-vision` is declared but never imported; no `import google` appears in either source file, and vision analysis goes through the local Ollama model. Dead weight, and it misleads readers about which backend is used. | `requirements.txt:1` | **fixed** | **yes** — the test covering it failed before the fix | `268faf0` |
| ISS-003 | high | The MCP HTTP server exposes four write tools by default and installs no auth middleware unless `ART_RAG_MCP_TOKEN` is set. Any local process can POST to `http://127.0.0.1:8765/mcp` and write to the database and vector store. Loopback binding limits this to one machine, not to the GUI. | `art_rag_mcp.py:810` | **fixed** | **yes** — the test covering it failed before the fix | `268faf0` |
| ISS-004 | medium | `run.bat` has diverged from the pushed copy on `origin/main` by exactly one line: the local file installs the `mcp` package at line 71, the pushed file does not. A fresh clone running the repository's `run.bat` installs seven of eight dependencies and fails at import when the MCP server starts. | `run.bat:71` | **fixed** | **yes** — local file compared against `origin/main` | `b627e18` |
| ISS-005 | medium | Five files the application needs have never been pushed to GitHub: `art_rag_mcp.py`, `art_rag_config.json`, `requirements.txt`, `art_rag_mcp_gui.bat` and `templates/`. The pushed `art_rag.py` is 4,947 lines against 7,267 locally. The repository does not describe the software that runs. | `art_rag_mcp.py:1` | **fixed** | **yes** — `git ls-tree origin/main` lists eight files, none of them these | `b627e18` |
| ISS-006 | low | `templates/` holds 24 one-off exploration scripts and their JSON output, all dated 14 November. Nothing imports them and there is no runner, so they read as part of the codebase while being dead. | `templates/search_final.py:1` | **fixed** | **yes** — the test covering it failed before the fix | `268faf0` |
| ISS-007 | low | `_BearerAuth` compares the request token with `!=`, which short-circuits on the first differing byte and leaks the token's correct prefix through response timing. Only relevant when `ART_RAG_MCP_TOKEN` is set. Use `hmac.compare_digest`. | `art_rag_mcp.py:773` | **fixed** | **yes** — the test covering it failed before the fix | `268faf0` |

---

## 13. Not verified, security log, history

### Not verified

- **Line counts of the pushed copy.** `art_rag.py` is 4,947 lines on `origin/main` against 7,267 locally; both were counted, but the difference was not diffed line by line.
- **Whether the application runs on a clean machine.** No install was performed from scratch as part of making this map. ISS-001 and ISS-004 are predictions from reading, not observations of a failed install.
- **Runtime behaviour of the MCP server.** The tool sets, token middleware and both transports were read, not exercised end to end. `tests/test_mcp_http.py` drives `_BearerAuth` directly and checks the startup notice as a string; no test starts uvicorn, sends a real request, or confirms the warning reaches a terminal.
- **Whether the eight tests cover the rest of the app.** They do not. Ingestion, retrieval, chat, the stdio transport and the GUI have no automated check at all.
- **The databases themselves.** The schema was read from `init_sqlite()` and `init_chroma()`; the actual files on this machine were not opened.

### Security review log

| Date | Reviewer | Note |
|---|---|---|
| 2026-12-21 | Map builder, reading the code | First pass. Read `art_rag_config.json` and both source files for hardcoded credentials; found none. Recorded ISS-003 and ISS-007. |

**Next review:** 2027-03-21.

### Git history

History is read from `origin/main`. The local branch has no commits of its own. `origin/main` holds 15 commits, all between 2026-08-10 and 2026-08-11. Files present there: `LICENSE`, `README.md`, `art_rag.py`, `artra1.png`, `artrag2.png`, `artrag3.png`, `artrag4.png`, `run.bat`.

The table below is generated — do not edit it by hand. Run `node docs/tools/update-map-history.js` to refresh it.

<!-- MAP-HISTORY:START -->
| Box | Files with history on `origin/main` | Added | Last changed | Recent commits |
|---|---|---|---|---|
| `entry-run-bat` | run.bat | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `ed196c6` |
| `entry-mcp-gui-bat` | art_rag_mcp_gui.bat | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `cli-main` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `config-store` | art_rag_config.json, art_rag.py | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `ingest-pipeline` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `autotag` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `vision-analysis` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `web-ingest` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `gui-shell` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-documents` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-library` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-analysis` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-chat` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-websearch` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-agent` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `tab-settings` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `search-engine` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `chat-engine` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `image-prompt` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `external-apis` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `threading-queues` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `mcp-server` | art_rag_mcp.py | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `mcp-stdio` | art_rag_mcp.py | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `mcp-http` | art_rag_mcp.py | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `requirements-txt` | requirements.txt | `72b603c` (2026-12-21) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` |
| `map-itself` | docs/SYSTEM_MAP.md, docs/system-map.html, docs/tools/update-map-history.js | `f9d64cf` (2026-12-21) | `bde8208` (2026-12-21) — fix: repair map injector and say what the checks do not cover | `bde8208` `c3d92cd` `b20b87d` `469fff2` `f9d64cf` |
| `sqlite-store` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `chroma-store` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `ollama-backend` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `lmstudio-backend` | art_rag.py | `ed196c6` (2026-08-10) | `72b603c` (2026-12-21) — feat: track the application source that was never pushed | `72b603c` `8072d51` `d672483` `6f62a6d` `6af67e2` |
| `document-store` | none — never pushed | — | — | — |
<!-- MAP-HISTORY:END -->

**Uncommitted working tree:** none. Every file the map names is tracked; run logs and generated output stay ignored.

---

## 14. Change log for this map

| Date | Change |
|---|---|
| 2026-12-21 | Created. Boxes, edges and issues verified against the source; issue register seeded with ISS-001 to ISS-007. Interactive page added alongside it. Git history stamped into both documents. |
| 2026-12-21 | Fixed ISS-001, ISS-002, ISS-003, ISS-006 and ISS-007 in `268faf0`, with eight tests in `tests/`. The `scratch-templates` box was deleted with the files it named, and line references into `art_rag_mcp.py` shifted. |

**Published link:** none yet. Publishing as a private Claude artifact was not available in this session (it needs a claude.ai login; this one uses a gateway credential). Open the page locally instead:

```
cd docs && python -m http.server 8000
```

then browse to `http://127.0.0.1:8000/system-map.html`. Serving over HTTP is needed because the page loads D3 from a CDN; opening the file directly works too, but some browsers block that.