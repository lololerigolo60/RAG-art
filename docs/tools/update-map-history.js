#!/usr/bin/env node
/**
 * update-map-history.js
 * =====================
 * Two jobs, one script:
 *
 *   --check-only   Verify the map's internal integrity and that SYSTEM_MAP.md and
 *                  system-map.html agree. Exits non-zero on any error.
 *   (default)      Read git history for the files behind each box and write
 *                  "added" / "last changed" / recent commits into both documents.
 *
 * The canonical box/edge/issue data lives in docs/system-map.html inside a
 * <script type="application/json" id="map-data"> block. Both documents are rendered
 * from it; this script reads it, never the reverse.
 *
 * Git history is read from origin/main: local main has no commits of its own, so a
 * bare `git log <file>` fails outright.
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const HTML_PATH = path.join(REPO_ROOT, 'docs', 'system-map.html');
const MD_PATH = path.join(REPO_ROOT, 'docs', 'SYSTEM_MAP.md');
const GIT_REF = 'origin/main';

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

function loadMapData() {
  if (!fs.existsSync(HTML_PATH)) {
    return { boxes: [], edges: [], issues: [], error: `missing ${path.relative(REPO_ROOT, HTML_PATH)}` };
  }
  const html = fs.readFileSync(HTML_PATH, 'utf8');
  const match = html.match(/<script[^>]*id="map-data"[^>]*>([\s\S]*?)<\/script>/);
  if (!match) {
    return { boxes: [], edges: [], issues: [], error: 'no <script id="map-data"> block in system-map.html' };
  }
  try {
    const data = JSON.parse(match[1]);
    return {
      ...data,
      boxes: data.boxes || [],
      edges: data.edges || [],
      issues: data.issues || [],
      error: null,
    };
  } catch (e) {
    return { boxes: [], edges: [], issues: [], error: `map-data is not valid JSON: ${e.message}` };
  }
}

// ---------------------------------------------------------------------------
// Integrity
// ---------------------------------------------------------------------------

/**
 * Assert the map is internally consistent. Returns {ok, errors[]}.
 *
 * Checked: every edge endpoint names a box that exists; no edge points at itself;
 * every file path a box claims exists on disk; every `file:line` pointer in an
 * issue location names a line within that file's current length.
 */
function checkIntegrity(boxes, edges, issues) {
  const errors = [];

  if (!boxes.length) {
    errors.push('BOXES is empty — nothing to check, the map would pass vacuously');
  }

  const ids = new Set(boxes.map((b) => b.id));

  for (const edge of edges) {
    if (!edge.from || !edge.to) {
      errors.push(`edge ${JSON.stringify(edge)} is missing "from" or "to"`);
      continue;
    }
    if (edge.from === edge.to) {
      errors.push(`edge ${edge.from} -> ${edge.to} points at itself`);
    }
    if (!ids.has(edge.from)) errors.push(`edge references unknown box "${edge.from}"`);
    if (!ids.has(edge.to)) errors.push(`edge references unknown box "${edge.to}"`);
  }

  for (const box of boxes) {
    if (!box.id) errors.push(`box ${JSON.stringify(box).slice(0, 60)} has no id`);
    if (!box.files || !box.files.length) errors.push(`box "${box.id}" lists no files`);
    for (const rel of box.files || []) {
      const abs = path.join(REPO_ROOT, rel);
      if (!fs.existsSync(abs)) errors.push(`box "${box.id}" references missing file "${rel}"`);
    }
  }

  for (const issue of issues || []) {
    if (!issue.id) errors.push(`issue ${JSON.stringify(issue).slice(0, 60)} has no id`);
    const loc = issue.location || '';
    const m = loc.match(/^(.*?):(\d+)$/);
    if (!m) {
      errors.push(`issue "${issue.id}" location "${loc}" is not "file:line"`);
      continue;
    }
    const abs = path.join(REPO_ROOT, m[1]);
    if (!fs.existsSync(abs)) {
      // A fix that deleted the file leaves a location nothing resolves any more. That is
      // the record of where the problem was, not a stale pointer — but only a fixed issue
      // naming its commit may claim it.
      if (issue.status === 'fixed' && issue.fixedCommit) continue;
      errors.push(`issue "${issue.id}" points at missing file "${m[1]}"`);
      continue;
    }
    const lineCount = fs.readFileSync(abs, 'utf8').split('\n').length;
    const lineNo = parseInt(m[2], 10);
    if (lineNo > lineCount) {
      errors.push(`issue "${issue.id}" points at ${m[1]}:${lineNo} but the file has only ${lineCount} lines`);
    }
  }

  return { ok: errors.length === 0, errors };
}

// ---------------------------------------------------------------------------
// Agreement between the two documents
// ---------------------------------------------------------------------------

function checkAgreement(data) {
  const boxes = data.boxes;
  const issues = data.issues || [];
  const errors = [];
  if (!fs.existsSync(MD_PATH)) {
    errors.push(`missing ${path.relative(REPO_ROOT, MD_PATH)} — cannot compare`);
    return { ok: false, errors };
  }
  const md = fs.readFileSync(MD_PATH, 'utf8');

  // Both directions, on whole ids: a box the page draws but the document does not
  // list sends the reader hunting, and one the document lists but the page does not
  // draw is the same lie the other way round. Substring matching misses both.
  const mdBoxes = declaredIds(md, /^## 1\./, /^## 2\./, 1);
  const mdIssues = declaredIds(md, /^## 12\./, /^## 13\./, 0);

  for (const box of boxes) {
    if (!mdBoxes.has(box.id)) errors.push(`box "${box.id}" is drawn by the page but not listed as a component in SYSTEM_MAP.md section 1`);
  }
  for (const id of mdBoxes) {
    if (!boxes.some((b) => b.id === id)) errors.push(`SYSTEM_MAP.md section 1 lists component "${id}" that the page does not draw`);
  }
  for (const issue of issues || []) {
    if (!mdIssues.has(issue.id)) errors.push(`issue "${issue.id}" is reported by the page but absent from SYSTEM_MAP.md section 12`);
  }
  for (const id of mdIssues) {
    if (!(issues || []).some((i) => i.id === id)) errors.push(`SYSTEM_MAP.md section 12 lists issue "${id}" that the page does not report`);
  }

  // The two documents must not give two different answers to "which commit".
  const mdCommit = (md.match(/<!-- MAP-STATE:START -->[\s\S]*?git HEAD `([0-9a-f]+)`[\s\S]*?<!-- MAP-STATE:END -->/) || [])[1];
  const htmlCommit = (data.meta || {}).describesCommit;
  if (!mdCommit) errors.push('SYSTEM_MAP.md is missing the MAP-STATE markers around its "git HEAD" sentence');
  else if (mdCommit !== htmlCommit) errors.push(`SYSTEM_MAP.md says git HEAD ${mdCommit} but the page says ${htmlCommit}`);

  return { ok: errors.length === 0, errors };
}

/**
 * Ids a markdown table declares, read out of one of its columns.
 * `start`/`end` are regexes anchoring the section; `column` is 0-based.
 */
function declaredIds(md, start, end, column) {
  const section = md.slice(md.search(new RegExp(start, 'm')), md.search(new RegExp(end, 'm')) === -1 ? undefined : md.search(new RegExp(end, 'm')));
  const ids = new Set();
  let inBody = false; // skip the header row: it is not an id
  for (const line of section.split('\n')) {
    if (!/^\|/.test(line.trim())) continue;
    const cells = line.trim().slice(1, -1).split('|').map((c) => c.trim());
    if (cells.length <= column) continue;
    if (/^:?-+:?$/.test(cells[column])) { inBody = true; continue; }
    if (!inBody) continue;
    // The column holds ids, written with or without backticks, one cell may hold several.
    for (const raw of cells[column].replace(/`/g, '').split(',')) {
      const id = raw.trim();
      if (/^[A-Za-z][\w-]*$/.test(id)) ids.add(id);
    }
  }
  return ids;
}

/**
 * Every `DATA.<key>` the page's script reads must exist in the JSON block.
 * A missing key throws mid-script and leaves a blank page with no error shown
 * to the reader — the one failure mode the Node checks used to miss entirely.
 */
function checkScriptKeys(data) {
  const errors = [];
  const html = fs.readFileSync(HTML_PATH, 'utf8');
  // Every inline <script> with no src attribute: the page's own code.
  const blocks = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  if (!blocks.length) {
    errors.push('could not find the page\'s inline <script> block — cannot check what data it reads');
    return { ok: false, errors };
  }
  const referenced = new Set(blocks.flatMap((b) => [...b.matchAll(/\bDATA\.([A-Za-z_$][\w$]*)/g)]).map((m) => m[1]));
  for (const key of referenced) {
    if (!(key in data)) errors.push(`the page reads DATA.${key} but map-data has no "${key}" — the script throws and the page renders blank`);
  }
  return { ok: errors.length === 0, errors };
}

// ---------------------------------------------------------------------------
// Git history
// ---------------------------------------------------------------------------

function gitHistoryFor(relPath) {
  try {
    const out = execFileSync(
      'git',
      ['log', GIT_REF, '--follow', '--format=%H%x1f%ad%x1f%s', '--date=short', '--', relPath],
      { cwd: REPO_ROOT, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 }
    );
    const rows = out.trim().split('\n').filter(Boolean).map((line) => {
      const [sha, date, subject] = line.split('\x1f');
      return { sha: sha.slice(0, 7), date, subject };
    });
    if (!rows.length) return null;
    return { added: rows[rows.length - 1], lastChanged: rows[0], recent: rows.slice(0, 5) };
  } catch (e) {
    return null;
  }
}

// ---------------------------------------------------------------------------
// History injection (default mode)
// ---------------------------------------------------------------------------

/**
 * Stamp git history onto each box and write it into both documents.
 *
 * A box's history is the most recently changed of its files that exists on
 * origin/main. Files with no history there are never pushed, and saying so beats
 * showing a date that would imply they are tracked.
 */
function stampHistory(boxes) {
  for (const box of boxes) {
    let best = null;
    for (const rel of box.files || []) {
      const h = gitHistoryFor(rel);
      if (h && (!best || h.lastChanged.date > best.lastChanged.date)) best = h;
    }
    // null means "not on origin/main", which the page renders as such.
    box.history = best;
  }
}

function writeHistoryIntoHtml(boxes, edges, issues) {
  const html = fs.readFileSync(HTML_PATH, 'utf8');
  const match = html.match(/(<script[^>]*id="map-data"[^>]*>)([\s\S]*?)(<\/script>)/);
  if (!match) throw new Error('no <script id="map-data"> block in system-map.html');
  const parsed = JSON.parse(match[2]);
  // One record per line: the block stays hand-editable after injection.
  const list = (arr) => '[\n' + arr.map((x) => '    ' + JSON.stringify(x)).join(',\n') + '\n  ]';
  const meta = Object.assign({}, parsed.meta, {
    describesCommit: gitHead(),
    historyRef: GIT_REF,
    generatedBy: 'docs/tools/update-map-history.js',
    nextReview: (parsed.meta || {}).nextReview || '2027-03-21',
  });
  // Spread what was already there. A fixed key list silently drops hand-added
  // top-level keys, and the page throws on the first one it misses.
  const body =
    '{\n' +
    Object.entries(Object.assign({}, parsed, { meta }))
      .map(([k, v]) => '  ' + JSON.stringify(k) + ': ' + (Array.isArray(v) ? list(v) : JSON.stringify(v)))
      .join(',\n') +
    '\n}';
  fs.writeFileSync(HTML_PATH, html.replace(match[0], match[1] + '\n' + body + '\n' + match[3]), 'utf8');
}

function gitHead() {
  try {
    return execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
  } catch (e) {
    return null;
  }
}

/**
 * Rewrite the one sentence that names the commit, so the document and the page
 * cannot give two different answers. The value is the commit this was generated
 * against, not HEAD: HEAD moves when the injection itself is committed.
 */
function writeStateIntoMd() {
  const md = fs.readFileSync(MD_PATH, 'utf8');
  if (!md.includes('<!-- MAP-STATE:START -->') || !md.includes('<!-- MAP-STATE:END -->')) {
    throw new Error('SYSTEM_MAP.md is missing the MAP-STATE markers');
  }
  const block =
    '<!-- MAP-STATE:START -->\n' +
    `**What state of the code it describes.** Generated against git HEAD \`${gitHead()}\` — that is the commit this text was written against, and anything committed after it is not described here. Uncommitted working-tree changes are included and listed in section 13. Git history is read from \`${GIT_REF}\`, whose newest commit is \`${originHead()}\`. The local branch has no commits of its own: the repository was initialised locally and the GitHub remote fetched as a read-only reference.\n` +
    '<!-- MAP-STATE:END -->';
  fs.writeFileSync(MD_PATH, md.replace(/<!-- MAP-STATE:START -->[\s\S]*?<!-- MAP-STATE:END -->/, block), 'utf8');
}

function originHead() {
  try {
    const out = execFileSync('git', ['log', GIT_REF, '-1', '--format=%h (%ad)', '--date=short'], { cwd: REPO_ROOT, encoding: 'utf8' });
    return out.trim();
  } catch (e) {
    return 'unavailable';
  }
}

function writeHistoryIntoMd(boxes) {
  const md = fs.readFileSync(MD_PATH, 'utf8');
  if (!md.includes('<!-- MAP-HISTORY:START -->') || !md.includes('<!-- MAP-HISTORY:END -->')) {
    throw new Error('SYSTEM_MAP.md is missing the MAP-HISTORY markers');
  }
  const rows = ['| Box | Files with history on `origin/main` | Added | Last changed | Recent commits |', '|---|---|---|---|---|'];
  for (const box of boxes) {
    if (box.history) {
      const tracked = (box.files || []).filter((f) => gitHistoryFor(f)).join(', ');
      rows.push(
        `| \`${box.id}\` | ${tracked} | \`${box.history.added.sha}\` (${box.history.added.date}) | ` +
          `\`${box.history.lastChanged.sha}\` (${box.history.lastChanged.date}) — ${box.history.lastChanged.subject} | ` +
          box.history.recent.map((c) => `\`${c.sha}\``).join(' ') + ' |'
      );
    } else {
      rows.push(`| \`${box.id}\` | none — never pushed | — | — | — |`);
    }
  }
  const block = '<!-- MAP-HISTORY:START -->\n' + rows.join('\n') + '\n<!-- MAP-HISTORY:END -->';
  fs.writeFileSync(MD_PATH, md.replace(/<!-- MAP-HISTORY:START -->[\s\S]*?<!-- MAP-HISTORY:END -->/, block), 'utf8');
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function runChecks() {
  const data = loadMapData();
  if (data.error) {
    console.log(`FAIL — ${data.error}`);
    return false;
  }
  const integrity = checkIntegrity(data.boxes, data.edges, data.issues);
  const agreement = checkAgreement(data);
  const scriptKeys = checkScriptKeys(data);

  const all = [...integrity.errors, ...agreement.errors, ...scriptKeys.errors];
  if (all.length) {
    console.log(`FAIL — ${all.length} problem(s):`);
    for (const e of all) console.log(`  - ${e}`);
    return false;
  }
  console.log(
    `PASS — ${data.boxes.length} boxes, ${data.edges.length} edges, ` +
      `${(data.issues || []).length} issues; integrity and agreement both clean.`
  );
  return true;
}

function runInject() {
  const html = fs.readFileSync(HTML_PATH, 'utf8');
  const m = html.match(/<script[^>]*id="map-data"[^>]*>([\s\S]*?)<\/script>/);
  const data = JSON.parse(m[1]);
  stampHistory(data.boxes || []);
  writeHistoryIntoHtml(data.boxes, data.edges, data.issues);
  writeStateIntoMd();
  writeHistoryIntoMd(data.boxes);
  console.log(`Wrote history for ${(data.boxes || []).length} boxes into both documents (ref ${GIT_REF}).`);
  return runChecks();
}

const checkOnly = process.argv.includes('--check-only');
const ok = checkOnly ? runChecks() : runInject();
process.exit(ok ? 0 : 1);