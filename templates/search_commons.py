"""
Liste les fichiers Commons PAR PRÉFIXE EXACT de nom (allimages + aiprefix).
Filtre par mime image. Retourne l'URL originale (nettoyée).
"""
import json, time, urllib.request, urllib.parse, pathlib, random

HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

NOMS = [
    ("Andy Warhol",        "Campbell's Soup Cans", "1962",
        ["Campbell's Soup Cans", "Andy Warhol - Campbell", "Andy Warhol Campbell"]),
    ("Andy Warhol",        "Marilyn Diptych", "1962",
        ["Marilyn Diptych", "Marilyn - Andy Warhol"]),
    ("Andy Warhol",        "Eight Elvis", "1963",
        ["Eight Elvis", "Andy Warhol - Eight Elvis"]),
    ("Roy Lichtenstein",   "Whaam!", "1963",
        ["Whaam"]),
    ("Roy Lichtenstein",   "Drowning Girl", "1963",
        ["Drowning Girl", "Roy Lichtenstein - Drowning Girl"]),
    ("Claes Oldenburg",    "Floor Burger", "1962",
        ["Floor Burger", "Oldenburg - Floor Burger", "Oldenburg Floor Burger"]),
    ("James Rosenquist",   "F-111", "1964",
        ["F-111", "Rosenquist"]),
    ("Robert Indiana",     "LOVE", "1964",
        ["Love by Robert Indiana", "Robert Indiana - Love", "Imperial Love Robert Indiana"]),
    ("Richard Hamilton",   "Just what is it that makes today's homes so different, so appealing?", "1956",
        ["Just What Is It That Makes Today", "Just what is it that makes today"]),
    ("Tom Wesselmann",     "Great American Suburban Backyard", "1963",
        ["Great American Suburban Backyard", "Tom Wesselmann - Great American", "Backyard"]),
]

def fetch_json(url, tries=6):
    last=None
    for i in range(tries):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last=e; wait=3+i*3+random.uniform(0,2); time.sleep(wait)
    raise last

def clean_url(u):
    return u.split("?")[0] if u else u

def allimages(prefix):
    u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
         "&list=allimages&aiprefix=" + urllib.parse.quote(prefix)
         + "&ailimit=25&aiprop=url|size|mime|width|height")
    d = fetch_json(u)
    out=[]
    for a in d.get("query",{}).get("allimages",[]):
        if a.get("mime") in ("image/jpeg","image/png","image/gif"):
            out.append({"title":a.get("name",""),"w":a.get("width"),"h":a.get("height"),"url":clean_url(a.get("url"))})
    return out

chosen=[]
print("=== Liste par préfixe exact (allimages) ===\n")
for artiste,oeuvre,annee,prefixes in NOMS:
    found=None
    for pref in prefixes:
        try:
            files=allimages(pref)
            print(f"[{artiste} :: {oeuvre}] '{pref}' -> {len(files)} fichier(s)")
            for f in files[:6]:
                print(f"    {f['w']}x{f['h']}  {f['title'][:60]}")
            if files:
                files.sort(key=lambda f:(f["w"] or 0)*(f["h"] or 0), reverse=True)
                found=files[0]
                chosen.append({"artiste":artiste,"oeuvre":oeuvre,"annee":annee,"url":found["url"],"file":found["title"],"w":found["w"],"h":found["h"]})
                break
        except Exception as e:
            print(f"    ERR {e}")
        time.sleep(2+random.uniform(0,1.5))
    if not found:
        print(f"    *** aucun ***\n")

pathlib.Path(r"D:\rag art\templates\pop_art_files.json").write_text(
    json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n--- {len(chosen)}/{len(NOMS)} fichiers retenus ---")
