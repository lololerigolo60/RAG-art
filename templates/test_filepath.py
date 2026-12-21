"""Teste Special:FilePath avec les noms exacts."""
import json, time, urllib.request, urllib.parse, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def head_ok(url):
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status==200, r.headers.get("Content-Type",""), r.headers.get("Content-Length","")
    except Exception as e:
        return False, str(e), ""

CANDS = [
 ("Tom Wesselmann","Still Life No. 20","1962",
   ["'Still%20Life%20-20'%2C%20mixed%20media%20work%20by%20--Tom%20Wesselmann--%2C%201962%2C%20--Albright-Knox%20Gallery--.jpg",
    "Still%20Life%20-%2020.jpg"]),
 ("James Rosenquist","Bowling Ball Eclipse","1960s",
   ["Bowling%20Ball%20Eclipse.jpg"]),
]
for a,o,n,cands in CANDS:
    got=None
    for c in cands:
        u=f"https://commons.wikimedia.org/wiki/Special:FilePath/{c}"
        ok,ct,cl = head_ok(u)
        print(f"  [{'OK' if ok else 'KO'}] {a} :: {o}  ({ct},{cl}B)", flush=True)
        if ok:
            got=u; break
        time.sleep(3)
    if got:
        print(f"    retenue: {got}", flush=True)
    print(flush=True)
