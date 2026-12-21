"""
Récupère les URLs d'image (thumb 1280px) pour 10 oeuvres Pop art
via l'API REST fr.wikipedia.org /page/summary (fiable).
Espacement 1.5s entre appels pour éviter le rate-limit.
Sortie : D:\rag art\templates\pop_art_images.json
"""
import json, time, urllib.request, pathlib

HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

# (artiste, oeuvre, annee, page_wiki)
OEVRES = [
    ("Andy Warhol",        "Campbell's Soup Cans",  "1962", "Campbell's_Soup_Cans"),
    ("Andy Warhol",        "Marilyn Diptych",       "1962", "Marilyn_Diptych"),
    ("Andy Warhol",        "Eight Elvis",           "1963", "Eight_Elvis"),
    ("Roy Lichtenstein",   "Whaam!",                "1963", "Whaam!"),
    ("Roy Lichtenstein",   "Drowning Girl",         "1963", "Drowning_Girl"),
    ("Claes Oldenburg",    "Floor Burger",          "1962", "Claes_Oldenburg"),
    ("James Rosenquist",   "F-111",                 "1964", "James_Rosenquist"),
    ("Robert Indiana",     "LOVE",                  "1964", "Robert_Indiana"),
    ("Richard Hamilton",   "Just what is it that makes today's homes so different, so appealing?", "1956", "Richard_Hamilton_(artist)"),
    ("Tom Wesselmann",     "Great American Suburban Backyard", "1963", "Tom_Wesselmann"),
]

def fetch_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

out = []
for artiste, oeuvre, annee, page in OEVRES:
    url = f"https://fr.wikipedia.org/api/rest_v1/page/summary/{page}"
    try:
        d = fetch_json(url)
        thumb = (d.get("thumbnail") or {}).get("source")
        # On demande une version plus grande (1280px) en remplaçant la largeur
        if thumb:
            # thumb.wikimedia.org/.../NNNpx-FILENAME -> 1280px
            if "thumb.wikimedia.org" in thumb:
                big = thumb.split("/thumb/")[0] + "/thumb/" + thumb.split("/thumb/")[1]
                # remplacer 330px par 1280px
                if "px-" in big:
                    big = big.replace("330px-", "1280px-", 1)
                thumb = big
            out.append({"artiste": artiste, "oeuvre": oeuvre, "annee": annee, "url": thumb})
            print(f"  [OK] {artiste} :: {oeuvre} ({annee})")
            print(f"       {thumb[:110]}")
        else:
            print(f"  [MISSING] {artiste} :: {oeuvre} ({annee}) — pas de thumbnail dans le summary")
    except Exception as e:
        print(f"  [ERR] {artiste} :: {oeuvre} :: {e}")
    time.sleep(1.5)

pathlib.Path(r"D:\rag art\templates\pop_art_images.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nFichier écrit : {len(out)}/{len(OEVRES)} URL")
