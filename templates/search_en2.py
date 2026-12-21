"""Trouve les bons titres EN via l'API search, puis récupère le thumbnail."""
import json, time, urllib.request, urllib.parse, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def fetch_json(url, tries=3):
    last=None
    for i in range(tries):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last=e; time.sleep(5+i*4)
    raise last

def find_title(query):
    u = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
         f"&list=search&srsearch={urllib.parse.quote(query)}&srlimit=3")
    d = fetch_json(u)
    return [s["title"] for s in d.get("query",{}).get("search",[])]

def summary_thumb(page):
    u = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(page)}"
    d = fetch_json(u)
    return (d.get("thumbnail") or {}).get("source",""), d.get("title","")

targets = [
    ("Andy Warhol","Eight Elvis","1963","Eight Elvis Warhol"),
    ("Tom Wesselmann","Great American Suburban Backyard","1963","Great American Suburban Backyard"),
    ("James Rosenquist","F-111","1964","F-111 painting Rosenquist"),
    ("Claes Oldenburg","Floor Burger","1962","Floor Burger Oldenburg"),
]
for artiste,oeuvre,annee,q in targets:
    try:
        titles = find_title(q)
        print(f"[{artiste} :: {oeuvre}] candidats: {titles}", flush=True)
        # essayer chaque titre
        got=False
        for t in titles[:3]:
            time.sleep(3)
            thumb,title = summary_thumb(t)
            if thumb:
                if "thumb.wikimedia.org" in thumb and "px-" in thumb:
                    thumb = thumb.replace("330px-","1280px-",1)
                print(f"    [OK] titre='{title}' {thumb[:90]}", flush=True)
                got=True
                break
            else:
                print(f"    [non] titre='{title}' pas d'image", flush=True)
        if not got:
            print(f"    *** aucun ***", flush=True)
    except Exception as e:
        print(f"    ERR {e}", flush=True)
    time.sleep(3)
