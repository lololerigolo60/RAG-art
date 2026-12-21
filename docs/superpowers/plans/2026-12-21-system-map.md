# Art RAG System Map — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce `docs/SYSTEM_MAP.md`, `docs/system-map.html` and `docs/tools/update-map-history.js` — an accurate, verified account of how Art RAG fits together, for humans and AI assistants.

**Architecture:** Read the source read-only, derive a box/edge inventory from what the code actually does, then render it twice — once as prose markdown, once as an interactive D3 page whose data lives in plain arrays at the top of its own `<script>`. A single Node script enforces integrity (edges resolve to boxes, referenced files exist), agreement between the two documents, and injects git history.

**Tech Stack:** Python 3.11 source under documentation (read-only), Node.js v26, D3 v7 from cdn.jsdelivr.net, CustomTkinter desktop app as the subject.

**Spec:** `docs/superpowers/specs/2026-12-21-system-map-design.md`

## Global Constraints

- **No source code changes.** `art_rag.py`, `art_rag_mcp.py`, `run.bat`, `art_rag_config.json`, `requirements.txt` are read-only. Only files under `docs/` are created or modified.
- **No secrets in output.** No passwords, keys, tokens, connection strings or personal data in either document. `art_rag_config.json` holds no credentials; `D:\.api_keys.json` is outside the project and must not be read.
- **Output language: English.** French UI labels (Documents, Library, Artwork Analysis, Chat, Web Search, Agent, Settings) are quoted as-is where the app uses them.
- **Git history ref is `origin/main`.** Local `main` has zero commits; plain `git log <file>` fails. Every history read must name the ref explicitly.
- **Commits are local only — never push.** Stage explicit paths (`git add docs/...`), never `git add -A`: the working tree holds `art_rag.db` (34 MB), `chroma_store/` (157 MB) and `venv/`, none of which belong in git.
- **Only report a bug you can point to.** Every issue register entry carries a `file:line`. Say whether it was reproduced or found by reading.
- **Fixed issues stay listed**, marked fixed with the commit that fixed them.
- **Box count 30–60**, arranged in the seven flow columns named in the spec.

## Review Focus

The five failure modes most likely to bite someone relying on this map, each pinned to a test in the task that owns it:

1. **An edge drawn that does not exist in code.** Worst case: it looks verified and sends an assistant to the wrong place. → Task 1, step 2.
2. **A `file:line` pointer that is stale or wrong.** The reader follows it and finds nothing — or finds the right file at a line the code has moved past. → Task 1, step 2, which validates each pointer against the file's current length.
3. **The page fails to draw when the D3 CDN is unreachable** — the app is described as "100% local", so a blank page contradicts the product's own promise. → Task 2, step 2.
4. **Secrets leaking into the map** via config values or log excerpts quoted in prose. → Task 3, step 2.
5. **Markdown and HTML drift apart after one is later edited**, so they contradict each other. → Task 4, step 2.

---

### Task 1: Verified inventory and issue register

The foundation. Everything else renders from this. Read-only against the source.

**Files:**
- Create: `docs/system-map.html` (data arrays at top of `<script>` only; no rendering yet)
- Create: `docs/tools/update-map-history.js` (integrity check portion — extended in Task 4)

**Interfaces:**
- Produces: a `BOXES` array of `{id, label, column, files[], summary}` and an `EDGES` array of `{from, to, type}`, plus an `ISSUES` array of `{id, severity, description, location, status, reproduced, fixedCommit}`. Field names match spec section 12's columns exactly (`fixedCommit` is null unless the issue is already fixed). IDs are stable strings used by both documents and by every later task.
- Consumes: nothing — this is the root.

- [ ] **Step 1: Survey the source read-only**

Read `art_rag.py` (7,267 lines), `art_rag_mcp.py` (857), `run.bat`, `art_rag_mcp_gui.bat`, `requirements.txt`, `art_rag_config.json`. Record for each GUI tab, CLI subcommand, MCP tool and external service the exact `file:line` where it is defined. Confirm the seven columns from the spec fit what the code actually does; if a component belongs to no column, add an eighth and say so in the map's section 14.

- [ ] **Step 2: Write the integrity check and let it fail**

In `docs/tools/update-map-history.js`, write `checkIntegrity(boxes, edges)` returning `{ok, errors[]}`. It must assert: every edge's `from` and `to` is a box id present in `BOXES`; every path in every box's `files[]` exists on disk; every `file:line` pointer in `ISSUES[].location` resolves to a line number within that file's current length (this is what catches a pointer that names the right file but a line the code has since moved past); no edge is self-referential.

Run: `node docs/tools/update-map-history.js --check-only`
Expected: FAIL — lists edges or file paths that do not resolve, proving the check has teeth rather than passing vacuously.

- [ ] **Step 3: Fill in `BOXES`, `EDGES`, `ISSUES` until the check passes**

Populate the arrays from the survey. Draw only connections confirmed in code — an unconfirmed edge is worse than a missing one. Seed the five findings already confirmed in recon (stale `requirements.txt`, unused `google-cloud-vision`, dead duplicate files, diverged `run.bat`, MCP write exposure) with their `file:line`, then add whatever the survey turns up.

Run: `node docs/tools/update-map-history.js --check-only`
Expected: PASS, `ok: true`, zero errors.

- [ ] **Step 4: Commit**

```bash
git add docs/system-map.html docs/tools/update-map-history.js
git commit -m "docs: add verified box/edge inventory and issue register"
```

---

### Task 2: The interactive page

**Files:**
- Modify: `docs/system-map.html` (add rendering, side panel, search, tabs)

**Interfaces:**
- Consumes: `BOXES`, `EDGES`, `ISSUES` from Task 1, unchanged.
- Produces: nothing consumed by later tasks; this file ships as published.

- [ ] **Step 1: Load the artifact-design skill**

REQUIRED before writing any part of this page — it governs title, description, theme tokens and size limits, and the page is published as a private Claude artifact.

- [ ] **Step 2: Implement rendering, and prove the CDN-failure path**

Draw the graph with D3 v7 from `cdn.jsdelivr.net`, with pan/zoom. Boxes sit in the seven columns; edges are coloured by type and the legend toggles each type. Clicking a box opens the side panel (summary, files, connections, data read/written, security notes, known issues, git history), highlights connected boxes and dims the rest. Search box, "Fit to screen" button, Esc clears.

For the CDN-failure path: wrap the D3 load and, if it fails, replace the graph area with a plain message naming the file to open locally and the command that serves it — not a blank page. Verify by loading the page with the network disabled in devtools.

- [ ] **Step 3: Build the three tabs**

Map, Bugs and known issues, Security — each showing its open count. Each issue links to its boxes; boxes carrying an open issue are visibly marked. The Security tab shows the review log and the next review date.

- [ ] **Step 4: Confirm it draws**

Open the page in a browser. Confirm the graph renders, every box is clickable, the legend toggles, search filters, Esc clears, and the tabs show correct counts. A page that has not been opened is not done.

- [ ] **Step 5: Commit**

```bash
git add docs/system-map.html
git commit -m "feat: interactive system map page"
```

---

### Task 3: The markdown reference

**Files:**
- Create: `docs/SYSTEM_MAP.md`

**Interfaces:**
- Consumes: `BOXES`, `EDGES`, `ISSUES` from Task 1. Issue IDs must match exactly.
- Produces: the document whose section 0 tells future editors which change updates which section.

- [ ] **Step 1: Write all 15 sections**

Follow the numbering pinned in the spec. Section 12's issue register reuses the Task 1 IDs verbatim — no renumbering, no new IDs here. Every `file:line` pointer comes from the survey, not from memory. Section 13 lists everything unconfirmed, the security review log, and a history table sourced from `origin/main`.

- [ ] **Step 2: Check for leaked secrets**

Grep both documents for credential-shaped strings before committing:

Run: `grep -nEi "(api[_-]?key|token|secret|password|connection string)[\"']?\s*[:=]" docs/SYSTEM_MAP.md docs/system-map.html`
Expected: no matches other than the words themselves describing the concept. Any real value found is a failure — remove it.

- [ ] **Step 3: Commit**

```bash
git add docs/SYSTEM_MAP.md
git commit -m "docs: add system map reference"
```

---

### Task 4: History injection and agreement enforcement

**Files:**
- Modify: `docs/tools/update-map-history.js`

**Interfaces:**
- Consumes: `BOXES[].files[]` from Task 1; both documents from Tasks 2 and 3.
- Produces: a script with three modes — `--check-only`, default (write history), and the agreement comparison.

- [ ] **Step 1: Implement history injection**

For each box, read `git log origin/main --follow -- <file>` for its files and write "added", "last changed" and recent commits into both documents. Boxes whose files are untracked in `origin/main` (everything except `art_rag.py` and `run.bat`) must say so explicitly rather than showing a misleading date.

- [ ] **Step 2: Implement the agreement check and let it fail**

Compare box IDs and issue IDs between the two documents and report mismatches. Run it against deliberately diverged input first to confirm it catches drift rather than passing vacuously, then against the real files.

Run: `node docs/tools/update-map-history.js --check-only`
Expected: PASS on the real files; a non-zero exit and named mismatches on the diverged fixture.

- [ ] **Step 3: Run the full check suite**

Run: `node docs/tools/update-map-history.js`
Expected: integrity passes, agreement passes, history written to both documents, exit code 0.

- [ ] **Step 4: Commit**

```bash
git add docs/system-map.html docs/SYSTEM_MAP.md docs/tools/update-map-history.js
git commit -m "feat: git history injection and document agreement check"
```

---

### Task 5: Publish and hand over

**Files:**
- Modify: `docs/SYSTEM_MAP.md` (record the artifact link)

**Interfaces:**
- Consumes: the finished `docs/system-map.html`.
- Produces: a private artifact URL recorded in section 14 of the markdown.

- [ ] **Step 1: Publish the page privately**

Publish `docs/system-map.html` as a Claude artifact. Private by default; it holds no credentials. Record the returned URL in `SYSTEM_MAP.md`. Republish to the same path on later updates rather than creating a new artifact.

- [ ] **Step 2: Re-run the checks after the link is written**

Run: `node docs/tools/update-map-history.js --check-only`
Expected: PASS — adding the link must not have broken agreement or integrity.

- [ ] **Step 3: Commit and report**

```bash
git add docs/SYSTEM_MAP.md
git commit -m "docs: record published map link"
```

Report to the partner: what was built, what could not be verified, and the most important problems found. Do not claim completeness for anything in section 13.