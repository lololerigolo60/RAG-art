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

function checkAgreement(boxes, issues) {
  const errors = [];
  if (!fs.existsSync(MD_PATH)) {
    errors.push(`missing ${path.relative(REPO_ROOT, MD_PATH)} — cannot compare`);
    return { ok: false, errors };
  }
  const md = fs.readFileSync(MD_PATH, 'utf8');

  for (const box of boxes) {
    if (!md.includes(box.id)) errors.push(`box "${box.id}" is absent from SYSTEM_MAP.md`);
  }
  for (const issue of issues || []) {
    if (!md.includes(issue.id)) errors.push(`issue "${issue.id}" is absent from SYSTEM_MAP.md`);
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
  // One record per line: the block stays hand-editable after injection.
  const list = (arr) => '[\n' + arr.map((x) => '    ' + JSON.stringify(x)).join(',\n') + '\n  ]';
  const meta = { describesCommit: gitHead(), historyRef: GIT_REF, generatedBy: 'docs/tools/update-map-history.js', nextReview: '2027-03-21' };
  const body =
    '{\n  "meta": ' + JSON.stringify(meta) + ',\n' +
    '  "columns": ' + JSON.stringify(currentColumns(html)) + ',\n' +
    '  "boxes": ' + list(boxes) + ',\n' +
    '  "edges": ' + list(edges) + ',\n' +
    '  "issues": ' + list(issues) + '\n}';
  fs.writeFileSync(HTML_PATH, html.replace(match[0], match[1] + '\n' + body + '\n' + match[3]), 'utf8');
}

// Columns are layout data the script must not lose; read them back out of the
// existing block rather than hardcoding a second copy.
function currentColumns(html) {
  const m = html.match(/<script[^>]*id="map-data"[^>]*>([\s\S]*?)<\/script>/);
  return JSON.parse(m[1]).columns || [];
}

function gitHead() {
  try {
    return execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
  } catch (e) {
    return null;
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
  const agreement = checkAgreement(data.boxes, data.issues);

  const all = [...integrity.errors, ...agreement.errors];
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
  writeHistoryIntoMd(data.boxes);
  console.log(`Wrote history for ${(data.boxes || []).length} boxes into both documents (ref ${GIT_REF}).`);
  return runChecks();
}

const checkOnly = process.argv.includes('--check-only');
const ok = checkOnly ? runChecks() : runInject();
process.exit(ok ? 0 : 1);