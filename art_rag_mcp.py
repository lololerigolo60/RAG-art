"""
art_rag_mcp.py
==============
Serveur MCP pour Art RAG : permet à un agent IA (Goose, Claude Desktop, etc.) de piloter
l'appli — chat, analyse d'œuvre, recherche web, lecture ET écriture dans la mémoire RAG.

Ce module est un simple adaptateur : TOUTE la logique (recherche, ingestion, vision, agent de
lacunes, historique) reste dans art_rag.py, qui est importé tel quel. Rien n'est dupliqué.

Deux modes de lancement
-----------------------
1) stdio (Goose lance le process lui-même) — à utiliser quand la GUI est FERMÉE :
       python art_rag_mcp.py
2) HTTP streamable (process déjà lancé) — à utiliser avec la GUI OUVERTE :
       python art_rag.py gui --mcp-port 8765        # GUI + serveur MCP dans le MÊME process
       python art_rag_mcp.py --transport http       # serveur seul (sans GUI)
   Un seul process doit posséder le dossier ChromaDB : n'ouvre pas la GUI ET un serveur stdio
   en même temps (deux processus qui écrivent dans le même index Chroma = risque d'index incohérent).

Dépendance :  pip install mcp            (SDK 1.x ET 2.x supportés)

Configuration Goose (config.yaml — Windows : %APPDATA%\\Block\\goose\\config\\config.yaml)
------------------------------------------------------------------------------------------
extensions:
  art_rag:                       # stdio
    name: Art RAG
    type: stdio
    cmd: C:\\chemin\\vers\\python.exe
    args: ["C:\\chemin\\vers\\art_rag_mcp.py"]
    envs: { PYTHONUTF8: "1" }
    timeout: 600
    enabled: true
  # --- ou bien, avec la GUI ouverte ---
  art_rag_http:
    name: Art RAG
    type: streamable_http
    uri: http://127.0.0.1:8765/mcp
    headers: {}                  # { Authorization: "Bearer <jeton>" } si ART_RAG_MCP_TOKEN est défini
    timeout: 600
    enabled: true

Variables d'environnement
-------------------------
    ART_RAG_HOME            dossier contenant art_rag.db et chroma_store (défaut : dossier de art_rag.py)
    ART_RAG_MCP_READ_ONLY   "1" => n'expose AUCUN outil d'écriture
    ART_RAG_MCP_TOKEN       jeton Bearer exigé en mode HTTP (optionnel)

Outils d'écriture : marqués readOnlyHint=False. En mode d'approbation de Goose
("Manual approval" / "Smart approval"), chaque écriture dans le RAG demande donc ta validation.
"""

import argparse
import asyncio
import collections
import functools
import hmac
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent

# ----- Compatibilité SDK MCP 1.x (FastMCP) / 2.x (MCPServer) -------------------------------
try:
    from mcp.server.mcpserver import MCPServer as _ServerClass          # SDK 2.x
except ImportError:                                                      # pragma: no cover
    try:
        from mcp.server.fastmcp import FastMCP as _ServerClass          # SDK 1.x
    except ImportError:
        _ServerClass = None

try:
    from mcp.types import ToolAnnotations
except ImportError:                                                      # pragma: no cover
    try:
        from mcp_types import ToolAnnotations
    except ImportError:
        ToolAnnotations = None

try:
    from mcp.server.mcpserver.exceptions import ToolError           # SDK 2.x
except ImportError:                                                  # pragma: no cover
    try:
        from mcp.server.fastmcp.exceptions import ToolError         # SDK 1.x
    except ImportError:
        ToolError = RuntimeError

core = None            # module art_rag (chargé paresseusement)
_state_lock = threading.RLock()
_conn = None           # connexion SQLite partagée (lecture/écriture via les fonctions de art_rag)
_collection = None     # collection ChromaDB
READ_ONLY = os.environ.get("ART_RAG_MCP_READ_ONLY", "") == "1"

SOURCES_ALLOWED = ("wikipedia", "met_museum", "artic", "wikimedia_commons", "ddgs")
DEFAULT_WEB_SOURCES = ["wikipedia", "met_museum", "ddgs"]


# ============================================================
# ÉTAT PARTAGÉ (chargement paresseux de art_rag, connexions)
# ============================================================

def _load_core():
    """Importe art_rag (déjà chargé si on tourne dans le process de la GUI)."""
    global core
    if core is None:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import art_rag as _core
        core = _core
    return core


def _resources():
    """(conn SQLite, collection Chroma) — créés une seule fois."""
    global _conn, _collection
    _load_core()
    with _state_lock:
        if _conn is None:
            _conn = core.init_sqlite(core.DB_PATH)
        if _collection is None:
            _collection = core.init_chroma()
    return _conn, _collection


def _j(obj):
    """Force un objet en JSON pur (tuples, Path, etc.)."""
    return json.loads(json.dumps(obj, default=str, ensure_ascii=False))


def _clip(text: str, max_chars: int) -> str:
    text = text or ""
    if max_chars and len(text) > max_chars:
        return text[:max_chars].rstrip() + f"… [+{len(text) - max_chars} chars]"
    return text


# ============================================================
# JOBS : les opérations lentes (LLM, ingestion) ne bloquent pas l'agent
# ============================================================
# Une extension Goose a un timeout (300 s par défaut). Les outils lents attendent donc au plus
# `wait_seconds` ; si l'opération n'est pas finie, ils rendent un job_id à interroger avec
# job_status() pendant que le travail continue en arrière-plan.

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="artrag-mcp")
_jobs: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
_jobs_lock = threading.Lock()


def _prune_jobs():
    with _jobs_lock:
        while len(_jobs) > 60:
            _jobs.popitem(last=False)


def _submit(name: str, fn):
    job = {"job_id": uuid.uuid4().hex[:10], "name": name, "status": "running",
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "result": None, "error": None}

    def runner():
        try:
            job["result"] = _j(fn())
            job["status"] = "done"
        except Exception as e:  # noqa: BLE001 - remonté à l'agent
            job["error"] = f"{type(e).__name__}: {e}"
            job["status"] = "error"
        job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    with _jobs_lock:
        _jobs[job["job_id"]] = job
    _prune_jobs()
    job["_future"] = _executor.submit(runner)
    return job


def _jobbed(fn):
    """Décorateur : exécute l'outil comme un job, attend `wait_seconds` au plus."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        wait = int(kwargs.get("wait_seconds", 240) or 240)
        job = _submit(fn.__name__, lambda: fn(*args, **kwargs))
        fut = asyncio.wrap_future(job["_future"])
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=max(5, wait))
        except asyncio.TimeoutError:
            return {"status": "running", "job_id": job["job_id"],
                    "hint": "Still running in the background. Call job_status(job_id) later."}
        if job["status"] == "error":
            raise ToolError(job["error"])
        return job["result"]
    return wrapper


def _threaded(fn):
    """Décorateur : exécute un outil court dans un thread (ne bloque jamais la boucle MCP)."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return _j(await asyncio.to_thread(fn, *args, **kwargs))
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"{type(e).__name__}: {e}") from e   # message visible par l'agent
    return wrapper


# ============================================================
# CACHE DES RÉSULTATS WEB (les résultats Met/AIC/Commons portent des données internes
# `_object_data` nécessaires à l'ingestion : l'agent ne manipule que des URLs)
# ============================================================

_result_cache: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
_cache_lock = threading.Lock()


def _cache_results(results: list):
    with _cache_lock:
        for r in results:
            _result_cache[r["url"]] = r
        while len(_result_cache) > 500:
            _result_cache.popitem(last=False)


def _result_for_url(url: str) -> dict:
    """Retrouve (ou reconstruit) le dict de résultat attendu par fetch_web_content/ingest_web_result."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http(s) URLs are accepted.")
    with _cache_lock:
        if url in _result_cache:
            return dict(_result_cache[url])
    m = re.match(r"^([a-z]{2,3})\.wikipedia\.org$", parsed.netloc)
    if m and parsed.path.startswith("/wiki/"):
        title = urllib.parse.unquote(parsed.path[len("/wiki/"):]).replace("_", " ")
        return {"source": "wikipedia", "title": title, "url": url, "snippet": "", "_lang": m.group(1)}
    if any(h in parsed.netloc for h in ("metmuseum.org", "artic.edu", "commons.wikimedia.org")):
        raise ValueError("This museum/Commons URL must come from a recent web_search or rag_investigate "
                         "call (its structured data is not re-fetchable by URL). Search again first.")
    return {"source": "ddgs", "title": "", "url": url, "snippet": ""}


def _public_result(r: dict, conn=None) -> dict:
    out = {k: v for k, v in r.items() if not k.startswith("_")}
    if conn is not None:
        try:
            out["already_ingested"] = bool(core.is_already_ingested(conn, r["url"]))
        except Exception:  # noqa: BLE001
            pass
    return out


# ============================================================
# OUTILS DE LECTURE — mémoire du RAG
# ============================================================

@_threaded
def rag_stats(check_backend: bool = False) -> dict:
    """Overview of the art knowledge base: number of sources/chunks, top courants/artistes/
    techniques/content types, storage paths and configured models. Call this first to see
    what the RAG knows. check_backend=True also lists the models served by Ollama/LM Studio."""
    conn, coll = _resources()
    with core._db_lock:
        stats = core.get_knowledge_base_stats(conn, top_n=20)
    stats.update({
        "vector_count": coll.count(),
        "db_path": str(Path(core.DB_PATH).resolve()),
        "chroma_dir": str(Path(core.CHROMA_DIR).resolve()),
        "llm_backend": core.LLM_BACKEND,
        "models": {
            "embed": core.OLLAMA_EMBED_MODEL, "chat": core.OLLAMA_ANSWER_MODEL,
            "vision": core.OLLAMA_VISION_MODEL, "autotag": core.OLLAMA_AUTOTAG_MODEL,
        },
        "read_only_server": READ_ONLY,
    })
    if check_backend:
        try:
            stats["backend_models"] = core.llm_list_models()
        except Exception as e:  # noqa: BLE001
            stats["backend_error"] = f"{type(e).__name__}: {e}"
    return stats


def _build_where(courant="", artiste="", oeuvre="", periode="", technique="",
                 type_contenu="", source_file=""):
    conds = {k: v for k, v in {
        "courant": courant, "artiste": artiste, "oeuvre": oeuvre, "periode": periode,
        "technique": technique, "type_contenu": type_contenu, "source_file": source_file,
    }.items() if v}
    if not conds:
        return None
    if len(conds) == 1:
        return conds
    return {"$and": [{k: v} for k, v in conds.items()]}


@_threaded
def rag_search(query: str, top_k: int = 8, courant: str = "", artiste: str = "", oeuvre: str = "",
               periode: str = "", technique: str = "", type_contenu: str = "",
               source_file: str = "", max_chars: int = 1500) -> dict:
    """Semantic search in the RAG (vector search, no LLM answer generation). Returns the raw
    excerpts with their source, tags and distance (lower = closer). Optional filters are EXACT
    matches on metadata (use rag_list_tags to see valid values). type_contenu is one of
    'document', 'analyse_oeuvre', 'web', 'note'. Read the excerpts yourself and cite source_file."""
    conn, coll = _resources()
    emb = core.get_embedding(query)
    if emb is None:
        raise RuntimeError(f"Embedding failed (is the backend running with model "
                           f"'{core.OLLAMA_EMBED_MODEL}'?). See the server log.")
    kwargs = {"query_embeddings": [emb], "n_results": max(1, min(int(top_k), 50))}
    where = _build_where(courant, artiste, oeuvre, periode, technique, type_contenu, source_file)
    if where:
        kwargs["where"] = where
    res = coll.query(**kwargs)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    hits = []
    for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
        hits.append({
            "rank": rank, "distance": round(float(dist), 4),
            "source_file": meta.get("source_file"), "chunk_index": meta.get("chunk_index"),
            "type_contenu": meta.get("type_contenu"), "courant": meta.get("courant"),
            "artiste": meta.get("artiste"), "periode": meta.get("periode"),
            "technique": meta.get("technique"), "oeuvre": meta.get("oeuvre"),
            "text": _clip(doc, max_chars),
        })
    return {"query": query, "count": len(hits), "filters": where, "hits": hits}


@_threaded
def rag_list_sources(sort: str = "recent", contains: str = "", limit: int = 100) -> dict:
    """List ingested sources (files, URLs, artwork analyses, notes) with chunk counts and tags.
    sort: 'recent' | 'name' | 'chunks'. contains: case-insensitive substring of source_file."""
    conn, _ = _resources()
    with core._db_lock:
        rows = core.list_ingested_sources(conn, sort=sort)
    if contains:
        rows = [r for r in rows if contains.lower() in r["source_file"].lower()]
    return {"total": len(rows), "sources": rows[:max(1, int(limit))]}


@_threaded
def rag_list_tags(field: str) -> dict:
    """Distinct values stored for a tag field, to build exact-match filters.
    field: 'courant' | 'artiste' | 'periode' | 'technique' | 'oeuvre'."""
    conn, _ = _resources()
    if field not in core.TAG_FIELDS:
        raise ValueError(f"field must be one of {sorted(core.TAG_FIELDS)}")
    with core._db_lock:
        values = core.get_distinct_tag_values(conn, field)
    return {"field": field, "count": len(values), "values": values}


@_threaded
def rag_get_source(source_file: str, offset: int = 0, limit: int = 20, max_chars: int = 3000) -> dict:
    """Read the chunks of ONE source in order (to read a whole document/page/analysis).
    source_file is the exact identifier shown by rag_list_sources / rag_search."""
    conn, _ = _resources()
    with core._db_lock:
        total = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file = ?", (source_file,)).fetchone()[0]
        rows = conn.execute(
            "SELECT chunk_index, text, courant, artiste, periode, technique, oeuvre, type_contenu "
            "FROM chunks WHERE source_file = ? ORDER BY chunk_index LIMIT ? OFFSET ?",
            (source_file, max(1, int(limit)), max(0, int(offset)))).fetchall()
    if total == 0:
        raise ValueError("Unknown source_file (use rag_list_sources).")
    return {"source_file": source_file, "total_chunks": total, "offset": offset, "chunks": [
        {"chunk_index": r[0], "text": _clip(r[1], max_chars), "courant": r[2], "artiste": r[3],
         "periode": r[4], "technique": r[5], "oeuvre": r[6], "type_contenu": r[7]} for r in rows]}


@_threaded
def rag_sql_select(sql: str, max_rows: int = 50, max_cell_chars: int = 1000) -> dict:
    """Run ONE read-only SQL SELECT on the SQLite database (cannot modify anything).
    Tables: chunks(id, source_file, chunk_index, text, courant, artiste, periode, technique,
    mots_cles, confiance_autotag, oeuvre, type_contenu, created_at);
    ingested_files(source_file, nb_chunks, ingested_at, content_hash, source_path, updated_at);
    conversations(id, title, created_at, updated_at);
    conversation_messages(id, conversation_id, role, content, created_at)."""
    _resources()
    db = Path(core.DB_PATH).resolve()
    ro = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
        ro.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        cur = ro.execute(sql)           # une seule instruction ; tout le reste est refusé
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(max(1, int(max_rows)))
        clipped = [[_clip(v, max_cell_chars) if isinstance(v, str) else v for v in r] for r in rows]
        return {"columns": cols, "row_count": len(clipped), "rows": clipped}
    finally:
        ro.close()


@_threaded
def chat_list_conversations(limit: int = 30) -> dict:
    """List saved chat conversations (same history as the GUI Discussion tab), newest first."""
    conn, _ = _resources()
    with core._db_lock:
        rows = core.list_conversations(conn)
    return {"conversations": [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in rows[:int(limit)]]}


@_threaded
def chat_get_conversation(conversation_id: str, last_n: int = 40, max_chars: int = 4000) -> dict:
    """Read the messages of a saved conversation (last_n most recent)."""
    conn, _ = _resources()
    with core._db_lock:
        msgs = core.load_conversation(conn, conversation_id)
    if not msgs:
        raise ValueError("Unknown or empty conversation_id.")
    return {"conversation_id": conversation_id, "total_messages": len(msgs),
            "messages": [{"role": m["role"], "content": _clip(m["content"], max_chars)}
                         for m in msgs[-int(last_n):]]}


@_threaded
def job_status(job_id: str) -> dict:
    """Status/result of a background job started by a slow tool (chat_send, art_analyze_image,
    rag_ingest_*, web_ingest, rag_investigate) that returned status='running'."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise ValueError("Unknown job_id (jobs are kept in memory, newest 60 only).")
    return {k: v for k, v in job.items() if not k.startswith("_")}


# ============================================================
# CHAT (même pipeline que l'onglet Discussion : routeur -> RAG -> réponse / prompt image)
# ============================================================

@_jobbed
def chat_send(message: str, conversation_id: str = "", top_k: int = 0,
              force_image_prompt: bool = False, wait_seconds: int = 240) -> dict:
    """Send a message to the app's art-expert chat (router -> RAG search -> local LLM answer, or
    structured 10-key image prompt when the user wants one / force_image_prompt=True).
    Conversation is persisted like in the GUI. Omit conversation_id to start a new one, reuse the
    returned conversation_id for follow-ups. Returns the answer plus the RAG sources used."""
    conn, _ = _resources()
    new = not conversation_id
    cid = conversation_id or str(uuid.uuid4())
    if new:
        core.create_conversation(conn, cid, core.make_conversation_title(message))
    history = core.load_conversation(conn, cid)
    history.append({"role": "user", "content": message})
    core.add_conversation_message(conn, cid, "user", message)

    stats: dict = {}
    result = core.process_chat_turn(history, top_k=top_k or core.TOP_K_DEFAULT,
                                    force_image_prompt=force_image_prompt, stats=stats)
    if result["kind"] == "image_prompt":
        content = result["content"]
        if "_error" in content:
            text = f"[ERROR] {content['_error']}"
        else:
            text = core.format_image_prompt_json(content)
            if "_warning" in content:
                text += f"\n[!] {content['_warning']}"
    else:
        text = result["content"]
    core.add_conversation_message(conn, cid, "assistant", text)

    if new:  # titre synthétique, comme la GUI (modèle léger)
        try:
            core.update_conversation_title(conn, cid, core.generate_conversation_title(message))
        except Exception:  # noqa: BLE001
            pass
    try:
        perf = core.format_llm_stats(stats)
    except Exception:  # noqa: BLE001
        perf = ""
    return {
        "conversation_id": cid, "kind": result["kind"], "answer": text,
        "route": result.get("route"),
        "sources": [{"source_file": c["metadata"].get("source_file"),
                     "chunk_index": c["metadata"].get("chunk_index"),
                     "distance": round(float(c["distance"]), 4)} for c in result.get("chunks", [])],
        "perf": perf,
    }


# ============================================================
# ANALYSE D'ŒUVRE
# ============================================================

def _resolve_image(image_path: str, image_url: str):
    """-> (Path, is_temp). Valide le chemin / télécharge l'URL vers un fichier temporaire."""
    if image_path:
        p = Path(image_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        if p.suffix.lower() not in core.IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image type. Allowed: {sorted(core.IMAGE_EXTENSIONS)}")
        return p, False
    if image_url:
        if urllib.parse.urlparse(image_url).scheme not in ("http", "https"):
            raise ValueError("image_url must be http(s).")
        data = core.download_image_bytes(image_url)
        if not data:
            raise RuntimeError("Could not download the image.")
        suffix = Path(urllib.parse.urlparse(image_url).path).suffix.lower()
        if suffix not in core.IMAGE_EXTENSIONS:
            suffix = ".jpg"
        return core.save_image_bytes_to_temp(data, suffix=suffix), True
    raise ValueError("Provide image_path or image_url.")


@_jobbed
def art_analyze_image(image_path: str = "", image_url: str = "", artiste: str = "", oeuvre: str = "",
                      courant: str = "", periode: str = "", technique: str = "",
                      ingest: bool = False, wait_seconds: int = 280) -> dict:
    """Analyze an artwork image with the local vision model (technique, style, composition...).
    Give a local image_path (Windows path ok) OR an image_url. artiste/oeuvre/courant are optional
    hints. ingest=True ALSO stores the analysis in the RAG (type 'analyse_oeuvre'), which writes
    to the knowledge base. Returns the analysis text."""
    conn, coll = _resources()
    path, is_temp = _resolve_image(image_path, image_url)
    try:
        analysis = core.analyze_artwork_vision(path, artiste=artiste, oeuvre=oeuvre, courant=courant)
    finally:
        if is_temp:
            try:
                path.unlink()
            except OSError:
                pass
    if not analysis:
        raise RuntimeError("Vision analysis failed (model missing / timeout?). See the server log.")
    out = {"analysis": analysis, "ingested": False}
    if ingest:
        if READ_ONLY:
            raise PermissionError("Server is read-only.")
        n = core.ingest_artwork_analysis(analysis, conn, coll, artiste=artiste, oeuvre=oeuvre,
                                         courant=courant, periode=periode, technique=technique,
                                         autotag=False, source_confidence="vision")
        out.update({"ingested": n > 0, "chunks_stored": n})
    return out


@_jobbed
def art_ingest_analysis(analysis_text: str, artiste: str = "", oeuvre: str = "", courant: str = "",
                        periode: str = "", technique: str = "", force: bool = False,
                        wait_seconds: int = 240) -> dict:
    """WRITE: store an artwork analysis text (written by you or by a model) in the RAG as type
    'analyse_oeuvre'. Same source id as the GUI: 'analyse::<artiste>::<oeuvre>'. Existing
    analysis of the same artist+work is skipped unless force=True (which replaces it)."""
    conn, coll = _resources()
    n = core.ingest_artwork_analysis(analysis_text, conn, coll, artiste=artiste, oeuvre=oeuvre,
                                     courant=courant, periode=periode, technique=technique,
                                     autotag=False, source_confidence="agent", force=force)
    return {"chunks_stored": n,
            "status": "ok" if n else "skipped (already ingested, or empty) — use force=True to replace",
            "source_file": f"analyse::{artiste or 'inconnu'}::{oeuvre or '<random>'}"}


# ============================================================
# RECHERCHE WEB
# ============================================================

def _check_sources(sources):
    sources = list(sources or DEFAULT_WEB_SOURCES)
    bad = [s for s in sources if s not in SOURCES_ALLOWED]
    if bad:
        raise ValueError(f"Unknown sources {bad}. Allowed: {list(SOURCES_ALLOWED)}")
    return tuple(sources)


@_threaded
def web_search(query: str, sources: Optional[list] = None, max_results_per_source: int = 5) -> dict:
    """Search reference sources for art content. sources (default wikipedia, met_museum, ddgs):
    wikipedia | met_museum | artic (Art Institute of Chicago) | wikimedia_commons | ddgs (web).
    Returns title/url/snippet per result and whether it is already in the RAG. Nothing is stored:
    use web_fetch to read a result, web_ingest to add it to the RAG."""
    conn, _ = _resources()
    results = core.web_search_all(query, sources=_check_sources(sources),
                                  max_results_per_source=max(1, min(int(max_results_per_source), 10)))
    _cache_results(results)
    return {"query": query, "count": len(results), "results": [_public_result(r, conn) for r in results]}


@_threaded
def web_fetch(url: str, max_chars: int = 6000) -> dict:
    """Read the full text of a web result (Wikipedia article, museum record, any web page) without
    storing it. Pass a URL returned by web_search or any http(s) page."""
    _resources()
    res = core.fetch_web_content(_result_for_url(url))
    if "_error" in res:
        raise RuntimeError(res["_error"])
    text = core.clean_text(res["text"])
    return {"title": res.get("title"), "url": res.get("url"), "total_chars": len(text),
            "text": _clip(text, max_chars)}


@_jobbed
def web_ingest(urls: list, force: bool = False, wait_seconds: int = 240) -> dict:
    """WRITE: fetch each URL and ingest it into the RAG (chunking, auto-tagging, embedding), source id
    = the URL, type 'web'. Already-ingested URLs are skipped unless force=True. Only ingest sources
    that are relevant and reliable. Slow for long pages: may return a job_id."""
    conn, coll = _resources()
    out = []
    for url in urls:
        try:
            r = core.ingest_web_result(_result_for_url(url), conn, coll, force=force)
        except Exception as e:  # noqa: BLE001
            r = {"status": "error", "message": f"{type(e).__name__}: {e}", "title": url}
        r["url"] = url
        out.append(r)
    return {"results": out}


@_jobbed
def rag_investigate(question: str, top_k: int = 8, max_iterations: int = 0,
                    sources: Optional[list] = None, wait_seconds: int = 280) -> dict:
    """Gap analysis (the app's 'Agent' tab): searches the RAG, judges whether the excerpts really
    answer the question, lists missing subtopics, and searches the web/museums for candidate
    sources rated by relevance (haute/moyenne/faible). It NEVER ingests: review the candidates,
    then call web_ingest on the good ones."""
    conn, _ = _resources()
    log: list = []
    res = core.agent_investigate(
        question, top_k=top_k, max_iterations=max_iterations or core.AGENT_MAX_ITERATIONS,
        sources=_check_sources(sources), log=log)
    cands = res.get("candidates", [])
    _cache_results(cands)
    return {
        "sufficient": res.get("sufficient"), "missing_subtopics": res.get("missing_subtopics"),
        "reason": res.get("reason"), "iterations": res.get("iterations"),
        "rag_excerpts": [{"source_file": c["metadata"].get("source_file"),
                          "chunk_index": c["metadata"].get("chunk_index"),
                          "text": _clip(c["text"], 600)} for c in res.get("chunks", [])[:10]],
        "candidates": [{**_public_result(c, conn), "relevance": c.get("_relevance"),
                        "relevance_note": c.get("_relevance_note")} for c in cands],
    }


# ============================================================
# ÉCRITURE DANS LE RAG (texte libre, fichier local)
# ============================================================

@_jobbed
def rag_ingest_text(text: str, source_name: str, courant: str = "", artiste: str = "", periode: str = "",
                    technique: str = "", oeuvre: str = "", mots_cles: Optional[list] = None,
                    type_contenu: str = "note", autotag: bool = True, force: bool = False,
                    wait_seconds: int = 240) -> dict:
    """WRITE: add your own text (research notes, synthesis, translated excerpt, facts you verified)
    to the RAG. Source id becomes 'agent::<source_name>' so its provenance is visible in answers.
    If you pass any of courant/artiste/periode/technique/oeuvre/mots_cles, those tags are used as
    is; otherwise the app auto-tags (autotag=True). Re-using a source_name with different text is
    refused unless force=True (replaces the old version)."""
    conn, coll = _resources()
    cleaned = core.clean_text(text)
    if not cleaned:
        raise ValueError("Empty text.")
    sid = f"agent::{source_name.strip()}"
    h = core.content_fingerprint(cleaned)
    state = core.get_ingestion_state(conn, sid)
    if state and not force:
        if state["content_hash"] == h:
            return {"status": "skip", "message": "Identical text already ingested.", "source_file": sid}
        return {"status": "conflict", "source_file": sid,
                "message": "A source with this name but different content exists. Use another "
                           "source_name, or force=True to replace it."}
    if force:
        core.delete_source_file(conn, coll, sid)
    manual = None
    if any((courant, artiste, periode, technique, oeuvre, mots_cles)):
        manual = {"courant": courant, "artiste": artiste, "periode": periode, "technique": technique,
                  "oeuvre": oeuvre, "mots_cles": list(mots_cles or []), "confiance_autotag": "agent"}
    ok, total = core.ingest_text_block(cleaned, sid, conn, coll, manual_metadata=manual,
                                       autotag=autotag, type_contenu=type_contenu or "note",
                                       skip_indices=core.get_processed_chunk_indices(conn, sid))
    if ok == total:
        core.mark_file_ingested(conn, sid, ok, h, sid)
        return {"status": "ok", "source_file": sid, "chunks_stored": ok}
    return {"status": "partial", "source_file": sid, "chunks_stored": ok, "chunks_expected": total,
            "message": "Some chunks failed (embedding?). Call again with the same arguments to retry only the missing ones."}


@_jobbed
def rag_ingest_file(path: str, courant: str = "", artiste: str = "", periode: str = "",
                    technique: str = "", autotag: bool = True, force: bool = False,
                    wait_seconds: int = 280) -> dict:
    """WRITE: ingest a local PDF/TXT/MD file into the RAG (same pipeline as the Documents tab).
    Unchanged files are skipped; a changed file replaces its previous version."""
    conn, coll = _resources()
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() not in core.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported type. Allowed: {sorted(core.SUPPORTED_EXTENSIONS)}")
    manual = None
    if any((courant, artiste, periode, technique)):
        manual = {"courant": courant, "artiste": artiste, "periode": periode,
                  "technique": technique, "oeuvre": "", "mots_cles": [], "confiance_autotag": "agent"}
    core.ingest_file(p, conn, coll, manual_metadata=manual, autotag=autotag, force=force)
    sid = core.make_local_source_id(p)
    state = core.get_ingestion_state(conn, sid)
    with core._db_lock:
        n = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file = ?", (sid,)).fetchone()[0]
    return {"source_file": sid, "fully_ingested": state is not None, "chunks_in_db": n}


# ============================================================
# ENREGISTREMENT DES OUTILS + SERVEUR
# ============================================================

INSTRUCTIONS = """\
Art RAG: a local knowledge base on art history and painting techniques (ChromaDB + SQLite), plus
the app's local-LLM chat, vision analysis and web research.

Workflow:
1. Start with rag_stats / rag_list_tags to see what is known, then rag_search (cite source_file).
   rag_get_source reads a whole source; rag_sql_select answers structural questions.
2. If the RAG does not answer well, use rag_investigate (gap analysis) or web_search + web_fetch.
3. Writing is deliberate: only call web_ingest / rag_ingest_text / art_ingest_analysis for content that is
   relevant and reliable; check 'already_ingested' first; give accurate tags. Never invent facts.
4. chat_send talks to the app's own art-expert LLM (persisted conversation, image-prompt mode).
5. Slow tools may return {status:'running', job_id}: poll job_status(job_id).
"""

_READ_TOOLS = [rag_stats, rag_search, rag_list_sources, rag_list_tags, rag_get_source, rag_sql_select,
               chat_list_conversations, chat_get_conversation, job_status, web_search, web_fetch,
               rag_investigate]
# chat_send / art_analyze_image écrivent seulement dans l'historique de chat (comme la GUI) ou, avec
# ingest=True, dans le RAG (refusé en lecture seule) : exposés dans les deux modes.
_CHAT_TOOLS = [chat_send, art_analyze_image]
_WRITE_TOOLS = [rag_ingest_text, rag_ingest_file, web_ingest, art_ingest_analysis]
_OPEN_WORLD = {"web_search", "web_fetch", "web_ingest", "rag_investigate", "art_analyze_image"}


def build_server(read_only: Optional[bool] = None):
    """Construit le serveur MCP (outils enregistrés)."""
    global READ_ONLY
    if _ServerClass is None:
        raise RuntimeError("Package 'mcp' missing: pip install mcp")
    if read_only is not None:
        READ_ONLY = read_only
    server = _ServerClass("art-rag", instructions=INSTRUCTIONS)

    def reg(fn, readonly: bool):
        ann = None
        if ToolAnnotations is not None:
            ann = ToolAnnotations(readOnlyHint=readonly, destructiveHint=False,
                                  idempotentHint=readonly, openWorldHint=fn.__name__ in _OPEN_WORLD)
        server.add_tool(fn, name=fn.__name__, annotations=ann)

    for fn in _READ_TOOLS:
        reg(fn, True)
    for fn in _CHAT_TOOLS:
        reg(fn, False)
    if not READ_ONLY:
        for fn in _WRITE_TOOLS:
            reg(fn, False)
    return server


class _BearerAuth:
    """Middleware ASGI minimal : exige 'Authorization: Bearer <jeton>' (mode HTTP)."""
    def __init__(self, app, token: str):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            got = dict(scope["headers"]).get(b"authorization", b"").decode()
            # compare_digest, pas != : ce dernier s'arrête au premier octet différent et
            # laisse deviner le bon préfixe par le temps de réponse (ISS-007).
            if not hmac.compare_digest(got.encode(), f"Bearer {self.token}".encode()):
                from starlette.responses import PlainTextResponse
                await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def startup_notice(host: str, port: int, token: str) -> str:
    """Bannière écrite sur stderr au démarrage du serveur HTTP.

    Extraite de serve_http pour être testable : sans jeton, l'endpoint est ouvert à
    tout processus local, et le dire avant que quelqu'un s'y fie (ISS-003).
    """
    mode = "lecture seule" if READ_ONLY else "lecture + écriture"
    line = f"[MCP] Art RAG — http://{host}:{port}/mcp  ({mode}"
    if token:
        return line + ", jeton requis)"
    return (
        line + ", SANS JETON)\n"
        "[MCP] Avertissement : ART_RAG_MCP_TOKEN n'est pas défini — tout processus de cette\n"
        "machine peut joindre ce endpoint et écrire dans la base. Définissez cette variable\n"
        "d'environnement pour exiger un jeton."
    )


def serve_http(host: str = "127.0.0.1", port: int = 8765, read_only: Optional[bool] = None):
    """Serveur HTTP streamable (bloquant). Endpoint : http://host:port/mcp"""
    import uvicorn
    server = build_server(read_only)
    try:                                   # SDK 1.x : réglages via settings
        server.settings.host, server.settings.port = host, port
    except Exception:  # noqa: BLE001
        pass
    try:
        app = server.streamable_http_app(host=host)       # SDK 2.x
    except TypeError:
        app = server.streamable_http_app()                # SDK 1.x
    token = os.environ.get("ART_RAG_MCP_TOKEN", "")
    if token:
        app = _BearerAuth(app, token)
    print(startup_notice(host, port, token), file=sys.stderr, flush=True)
    uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning")).run()


def start_in_background(host: str = "127.0.0.1", port: int = 8765, read_only: Optional[bool] = None):
    """Lance le serveur HTTP dans un thread daemon (utilisé par `art_rag.py gui --mcp-port`)."""
    t = threading.Thread(target=serve_http, args=(host, port, read_only), daemon=True, name="artrag-mcp-http")
    t.start()
    return t


def serve_stdio(read_only: Optional[bool] = None):
    """Serveur stdio. Le protocole garde le VRAI stdout ; tous les print() de art_rag partent sur stderr
    (sinon le moindre print corromprait le flux JSON-RPC)."""
    import anyio
    from io import TextIOWrapper
    from mcp.server.stdio import stdio_server

    proto_fd = os.dup(1)
    os.dup2(2, 1)                                           # écritures natives -> stderr
    proto_out = os.fdopen(proto_fd, "wb", closefd=False)
    sys.stdout = sys.stderr                                 # print() Python -> stderr
    for stream in (sys.stderr,):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")   # console Windows cp1252
        except Exception:  # noqa: BLE001
            pass

    server = build_server(read_only)
    low = getattr(server, "_lowlevel_server", None) or getattr(server, "_mcp_server")

    async def run():
        out = anyio.wrap_file(TextIOWrapper(proto_out, encoding="utf-8", newline="\n"))
        async with stdio_server(stdout=out) as (r, w):
            await low.run(r, w, low.create_initialization_options())

    anyio.run(run)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Serveur MCP pour Art RAG")
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--read-only", action="store_true", help="N'expose aucun outil d'écriture dans le RAG")
    ap.add_argument("--home", default=os.environ.get("ART_RAG_HOME", ""),
                    help="Dossier contenant art_rag.db et chroma_store (défaut : dossier de art_rag.py)")
    args = ap.parse_args(argv)

    # DB_PATH / CHROMA_DIR sont relatifs dans art_rag.py : on fixe le dossier de travail, sinon un
    # lancement par Goose (autre cwd) créerait une base vide ailleurs.
    os.chdir(args.home or HERE)
    _load_core()
    print(f"[MCP] base : {Path(core.DB_PATH).resolve()} | chroma : {Path(core.CHROMA_DIR).resolve()}",
          file=sys.stderr, flush=True)
    ro = args.read_only or READ_ONLY
    if args.transport == "stdio":
        serve_stdio(ro)
    else:
        serve_http(args.host, args.port, ro)


if __name__ == "__main__":
    main()
