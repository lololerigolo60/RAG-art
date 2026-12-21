"""Pour chaque oeuvre manquante, récupère les images de l'article Wikipédia FR (prop=images)
et en choisit la plus grande."""
import json, time, urllib.request, urllib.parse, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

MANQUANTS = [
    ("Andy Warhol","Marilyn Diptych","1962","Marilyn_Diptych"),
    ("Andy Warhol","Eight Elvis","1963","Eight_Elvis"),
    ("Claes Oldenburg","Floor Burger","1962","Claes_Oldenburg"),
    ("James Rosenquist","F-111","1964","James_Rosenquist"),
    ("Richard Hamilton","Just what is it that makes today's homes so different, so appealing?","1956","Richard_Hamilton_(artist)"),
    ("Tom Wesselmann","Great American Suburban Backyard","1963","Tom_Wesselmann"),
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

for artiste,oeuvre,annee,page in MANQUANTS:
    # 1) Récupérer les images de la page
    u = ("https://fr.wikipedia.org/w/api.php?action=query&format=json"
         f"&titles={urllib.parse.quote(page)}&prop=images&imlimit=50")
    try:
        d = fetch_json(u)
        pages = list(d["query"]["pages"].values())
        imgs = pages[0].get("images", [])
        print(f"[{artiste} :: {oeuvre}] {len(imgs)} image(s) dans l'article")
        for im in imgs[:10]:
            print(f"    {im['title'][:70]}")
    except Exception as e:
        print(f"  ERR {e}")
    time.sleep(1.5)
    print()
