"""Reteste les URLs KO + variantes + cherche des replacements."""
import json, time, urllib.request, urllib.parse, random, pathlib
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def head_ok(url):
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status==200, r.headers.get("Content-Type","")
    except Exception as e:
        return False, str(e)

TESTS = [
 ("Roy Lichtenstein","Drowning Girl","1963",
   ["https://upload.wikimedia.org/wikipedia/commons/b/be/Drowning_Girl_Thought_Bubble.png",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/Drowning_Girl_Thought_Bubble.png/800px-Drowning_Girl_Thought_Bubble.png",
    "https://commons.wikimedia.org/wiki/Special:FilePath/Drowning_Girl_Thought_Bubble.png"]),
 ("Robert Indiana","LOVE (1964)","1964",
   ["https://upload.wikimedia.org/wikipedia/commons/thumb/2/25/Love_by_Robert_Indiana_01.jpg/1280px-Love_by_Robert_Indiana_01.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/1/1d/11._Love_by_Robert_Indiana_%28rue_Tamanian%29.jpg",
    "https://commons.wikimedia.org/wiki/Special:FilePath/Love_by_Robert_Indiana_01.jpg"]),
 ("Richard Hamilton","Just what is it that makes today's homes so different, so appealing?","1956",
   ["https://upload.wikimedia.org/wikipedia/en/f/ff/Hamilton-appealing2.jpg",
    "https://commons.wikimedia.org/wiki/Special:FilePath/Just_what_is_it_that_makes_today%27s_homes_so_different%2C_so_appealing%3F_1956_Richard_Hamilton.jpg"]),
]
ok_urls={}
for a,o,n,cands in TESTS:
    got=None
    for u in cands:
        ok,ct = head_ok(u)
        print(f"  [{'OK' if ok else 'KO'}] {a} :: {o} -> {u[:80]} ({ct})", flush=True)
        if ok:
            got=u; break
        time.sleep(3)
    if got:
        ok_urls[o]=got
        print(f"    -> retenue: {got[:90]}", flush=True)
    time.sleep(3)

print("\nValides:", list(ok_urls.keys()))
pathlib.Path(r"D:\rag art\templates\pop_art_replacements.json").write_text(
    json.dumps(ok_urls, indent=2, ensure_ascii=False), encoding="utf-8")
