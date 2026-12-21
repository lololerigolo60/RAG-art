# System map for Art RAG — design

**Date:** 2026-12-21
**Status:** approved by the partner, 2026-12-21

## Intent and why

Art RAG is a single-file Python application (7,267 lines) that has grown several
entry points and two storage engines without a written account of how they connect.
Nobody — human or AI assistant — can safely change one part without knowing what
else reads it. The map exists to make those hidden connections visible *before* an
edit, not after a break.

It is documentation, not a refactor: the map reports problems and fixes nothing.

## What gets built

Three files, all new. The checks described under "How the work is checked" are run by
the builder and reported — they are not shipped as extra tooling, because three files do
not justify a fourth. `update-map-history.js` carries the agreement check so drift is
caught whenever history is refreshed, which is the moment it could otherwise go unnoticed.

1. `docs/SYSTEM_MAP.md` — the reference document.
2. `docs/system-map.html` — one self-contained interactive page (D3 graph, side panel,
   search, three tabs).
3. `docs/tools/update-map-history.js` — reads git history for the files behind each box
   and writes "added" / "last changed" / recent commits back into both files above.

### The 15 sections of `SYSTEM_MAP.md`

Numbering is load-bearing: the HTML tabs, the issue IDs and every cross-reference depend
on it.

| # | Section |
|---|---------|
| 0 | Keeping this map current — which change requires updating which section |
| 1 | Architecture at a glance — parts, technologies, storage, hosting |
| 2 | The most critical chain — the one path everything depends on, step by step |
| 3 | Security map — each area, the control that exists (or "None"), where it is |
| 4 | Shared infrastructure — start-up, data on disk or database, settings and defaults, shared styling |
| 5 | The main screens, API or command surface |
| 6 | Feature maps — for each feature, what the user does and what happens |
| 7 | "I changed X" — what else is affected, what could break |
| 8 | Data index — each table, file or store operation and who uses it |
| 9 | Troubleshooting — symptom, likely cause, what to check |
| 10 | Entry points — every way into the system |
| 11 | Test plan — what to check by hand, what automated tests exist |
| 12 | Issue register — ID, severity, description, location, status |
| 13 | Not verified — everything unconfirmed, plus a security review log and git history table |
| 14 | Change log for the map itself |

### The seven flow columns of the HTML graph

Startup → Inputs → Main screens → Actions → Background work → Operations and release →
Data and outside services. Box count typically 30–60, named in the project's own
vocabulary (French UI labels kept as-is where the app uses them).

## Goals

- A reader who has never seen Art RAG can explain how a question typed in the Chat tab
  reaches Ollama and comes back, naming every file and store it touches.
- An AI assistant asked to change one feature can list, from the map alone, what else
  that change affects.
- Every claim in the map is either verified in code (with a `file:line` pointer) or
  listed under "Not verified". No third category.

## Non-goals

- Fixing any bug. The issue register describes; it does not patch.
- Refactoring, splitting the 7,267-line file, or adding tests for the app itself.
- Covering `templates/` (a folder of ~20 ad-hoc scraper scripts and JSON dumps, misnamed)
  beyond noting in the issue register that it is not a template directory.

## Anti-goals — what would make this a failure even if it works

- A map that reads as though written from filenames and old docs rather than code.
- Connections drawn on plausibility. An unconfirmed edge is worse than a missing one,
  because it looks verified.
- Secrets in the output. No passwords, keys, tokens, connection strings or personal data
  in either file. (Checked: `art_rag_config.json` holds no credentials; no API keys are
  hardcoded in the sources.)

## Constraints

- **No source code changes.** Read-only against `art_rag.py`, `art_rag_mcp.py`,
  `run.bat`, `art_rag_config.json`.
- **Data stays out of the map.** `art_rag.db` (34 MB), `chroma_store/` (157 MB) and
  `documents/` are described by schema and path, never dumped.
- **Git history is available but partial.** `.git` now exists locally and tracks
  `origin/main`, whose last commit is 2026-08-11. Only `art_rag.py` and `run.bat` are
  tracked, and the tracked `art_rag.py` (4,947 lines) predates the working tree
  (7,267 lines). Per-box history is therefore honest only for those two files; every
  other box says so explicitly rather than showing a misleading date.

## Approaches

The spec fixes most of the *how* — D3, one HTML file, plain arrays at the top of the
script. Three things were genuinely open.

**Where D3 comes from.** Inline it into the HTML (truly offline, ~280 KB file) or load
it from a CDN (small file, needs network). *Chosen: CDN.* This project is published as a
private Claude artifact, which only permits CDN script loads; and the page shows a plain
message if the load fails. The alternative would break publishing to buy offline use of
a page nobody runs offline.

**How the two files stay in agreement.** Generate the HTML from the markdown (single
source of truth, but needs a build step) or keep both hand-written with a check that
compares them. *Chosen: hand-written plus an explicit comparison* inside
`update-map-history.js`, which already writes to both. A build step is more machinery
than three files justify; the comparison fails loudly rather than auto-reconciling, so
drift surfaces instead of being papered over.

**How much of the app to box.** One box per Python module (2 boxes — useless) or one per
meaningful component (~30–60, as the spec asks). *Chosen: per component*, grouped into
the 7 flow columns the spec names. The coarse option documents nothing an assistant can
use.

## Decided by the partner

- Publish the HTML privately as a Claude artifact and record its link in `SYSTEM_MAP.md`.
- Republish to the same link on later updates rather than creating new artifacts.

Order of work follows from that: build the HTML, publish it, then write the real URL into
`SYSTEM_MAP.md`. The markdown never ships with a placeholder link. Publishing sends the
page's contents to claude.ai; it is private by default and holds no credentials.

## Calls made by the builder

Settled without asking, because a sensible builder could decide them and none changes
what gets built:

- **The agreement check lives inside `update-map-history.js`**, not in a separate script.
  It compares box IDs and issue IDs between the two files and fails loudly on mismatch
  rather than silently reconciling — a script that writes to both files cannot detect
  drift by writing alone, so the check is explicit and separate from the write.
- **The markdown is authoritative for prose.** The HTML's plain arrays at the top of its
  script are canonical for boxes and edges, since the spec puts them there and they are
  what the graph renders. Neither file is generated from the other; both are hand-written
  and checked against each other.
- **The issue register is uncapped**, but every entry must be pointable at a `file:line`.
  Severity is required by section 12's own column list, so it is not optional. No effort
  estimates — the map reports, it does not schedule.
- **`origin/main` is the history ref.** Local `main` has no commits, so plain
  `git log <file>` fails; the script must read from the remote-tracking branch.
- **Dead duplicates get boxes marked dead**, not deletion — the task forbids source
  changes, and an assistant that finds them needs to know they are inert.
- **`art_rag_mcp_gui.bat` is an entry point** and appears in section 10.
- **Output is in English**, matching this document; French UI strings are quoted as-is.

## Left to the builder

- Exact box list, column assignment and edge set — whatever the code actually shows.
- Colour choices within the dark theme, using the product's own colours.
- The specific bugs found. The register is populated by reading, not by a preset list.

## Known findings to seed the issue register

These were confirmed during recon and belong in section 12 with `file:line` pointers:

| ID | Finding | Evidence |
|----|---------|----------|
| REL-01 | `requirements.txt` lists only `google-cloud-vision` and `pillow`; the app needs customtkinter, chromadb, pypdf, requests, ddgs, trafilatura, mcp — installed ad-hoc by `run.bat` instead | `requirements.txt` vs `run.bat` |
| BUG-01 | `google-cloud-vision` is a declared dependency but never imported; vision runs through Ollama | no import in either source file |
| BUG-02 | Dead duplicates sit beside live code: `art_rag - Copie.py` (older, 6,798 lines) and `art_rag_mcp - Copie.py` (byte-identical to its live twin) | file comparison |
| BUG-03 | `run.bat` and the pushed `run.bat` differ; local copy is untracked-by-content | `cmp` |
| SEC-01 | MCP HTTP server binds 127.0.0.1 on a fixed port 8765 with optional bearer token; write tools exposed unless `--mcp-read-only` | `art_rag_mcp.py` |

## How the work is checked

Before handing over: every edge refers to an existing box, every referenced file exists,
the page's script runs, and the markdown and HTML agree. Then open the page and confirm
it draws. The partner is told what could not be verified and the most important problems
found — not just that it is done.