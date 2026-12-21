"""Itération ciblée sur les oeuvres manquantes : variantes de préfixes allimages."""
import json, time, urllib.request, urllib.parse, pathlib, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

MANQUANTS = [
    ("Andy Warhol","Marilyn Diptych","1962",
        ["Marilyn (Andy Warhol)","Marilyn Warhol","Marilyn (Warhol)","Marilyn - Warhol","Marilyn Diptych ("]),
    ("Andy Warhol","Eight Elvis","1963",
        ["Elvis (Andy Warhol)","Elvis Warhol","Elvis (Warhol)","Eight Elvis (","Elvis (19"]),
    ("Claes Oldenburg","Floor Burger","1962",
        ["Oldenburg, Floor Burger","Floor Burger (","Oldenburg - Floor","Oldenburg Floor"]),
    ("James Rosenquist","F-111","1964",
        ["Rosenquist, F-111","F-111 (James Rosenquist)","F-111 (Rosenquist)","James Rosenquist - F","Rosenquist - F-111"]),
    ("Richard Hamilton","Just what is it that makes today's homes so different, so appealing?","1956",
        ["Just What Is It That Makes Today's Homes","Just What Is It That Makes","Just what is it that makes today's homes"]),
    ("Tom Wesselmann","Great American Suburban Backyard","1963",
        ["Great American Suburban","Suburban Backyard (","Great American Suburban Backyard (","Wesselmann - Great American Suburban"]),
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

def allimages(prefix):
    u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
         "&list=allimages&aiprefix=" + urllib.parse.quote(prefix)
         + "&ailimit=25&aiprop=url|size|mime|width|height")
    d = fetch_json(u)
    out=[]
    for a in d.get("query",{}).get("allimages",[]):
        if a.get("mime") in ("image/jpeg","image/png","image/gif"):
            out.append({"title":a.get("name",""),"w":a.get("width"),"h":a.get("height"),"url":a.get("url","").split("?")[0]})
    return out

print("=== Itération ciblée sur manquants ===\n")
for artiste,oeuvre,annee,prefixes in MANQUANTS:
    done=False
    for pref in prefixes:
        try:
            files=allimages(pref)
            print(f"[{artiste} :: {oeuvre}] '{pref}' -> {len(files)}")
            for f in files[:4]:
                print(f"    {f['w']}x{f['h']}  {f['title'][:60]}")
            if files:
                files.sort(key=lambda f:(f["w"] or 0)*(f["h"] or 0), reverse=True)
                print(f"    ** RETENU: {files[0]['title']} ({files[0]['w']}x{files[0]['h']})")
                print(f"       {files[0]['url'][:100]}")
                done=True
                break
        except Exception as e:
            print(f"    ERR {e}")
        time.sleep(2+random.uniform(0,1.5))
    if not done:
        print(f"    *** toujours aucun ***\n")
    print()
