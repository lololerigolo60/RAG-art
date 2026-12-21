"""Recherche images manquantes via Wikipédia EN. Fewer retries, longer spacing."""
import json, time, urllib.request, urllib.parse, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def fetch_json(url, tries=4):
    last=None
    for i in range(tries):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last=e
            wait=5+i*4
            print(f"      retry{i+1} {e} wait{wait}s", flush=True)
            time.sleep(wait)
    raise last

MANQUANTS_EN = [
    ("Andy Warhol","Marilyn Diptych","1962","Marilyn_Diptych"),
    ("Andy Warhol","Eight Elvis","1963","Eight_Elvis"),
    ("Richard Hamilton","Just what is it that makes today's homes so different, so appealing?","1956","Just_what_is_it_that_makes_today%27s_homes_so_different%2C_so_appealing%3F"),
    ("Tom Wesselmann","Great American Suburban Backyard","1963","Great_American_Suburban_Backyard"),
    ("James Rosenquist","F-111","1964","F-111_(painting)"),
    ("Claes Oldenburg","Floor Burger","1962","Floor_Burger"),
]

results=[]
for artiste,oeuvre,annee,page in MANQUANTS_EN:
    u = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page}"
    try:
        d = fetch_json(u)
        thumb = (d.get("thumbnail") or {}).get("source","")
        title = d.get("title","?")
        if thumb:
            if "thumb.wikimedia.org" in thumb and "px-" in thumb:
                thumb = thumb.replace("330px-", "1280px-", 1)
            results.append({"artiste":artiste,"oeuvre":oeuvre,"annee":annee,"url":thumb})
            print(f"[OK] {artiste} :: {oeuvre} ({annee})  <- {title}", flush=True)
            print(f"     {thumb[:100]}", flush=True)
        else:
            print(f"[MISSING] {artiste} :: {oeuvre} — {title}", flush=True)
    except Exception as e:
        print(f"[ERR] {artiste} :: {oeuvre} — {e}", flush=True)
    time.sleep(4)

import pathlib, json as j
pathlib.Path(r"D:\rag art\templates\pop_art_en.json").write_text(j.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n--- {len(results)}/{len(MANQUANTS_EN)} ---", flush=True)
