"""Dernière passe ciblée pour Oldenburg / Rosenquist / Wesselmann."""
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

def allimages(prefix):
    u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
         "&list=allimages&aiprefix=" + urllib.parse.quote(prefix)
         + "&ailimit=20&aiprop=url|size|mime|width|height")
    d = fetch_json(u)
    out=[]
    for a in d.get("query",{}).get("allimages",[]):
        if a.get("mime") in ("image/jpeg","image/png","image/gif"):
            out.append({"title":a.get("name",""),"w":a.get("width"),"h":a.get("height"),"url":a.get("url","").split("?")[0]})
    return out

def en_summary(page):
    u = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(page)}"
    d = fetch_json(u)
    t=(d.get("thumbnail") or {}).get("source","")
    if t and "thumb.wikimedia.org" in t and "px-" in t:
        t=t.replace("330px-","1280px-",1)
    return t, d.get("title","")

targets = [
    ("Claes Oldenburg","Floor Burger","1962",[("allimages","Floor Burger, Claes Oldenburg"),("allimages","Oldenburg, Floor Burger"),("en","Soft sculpture"),("en","Floor_Burger")]),
    ("James Rosenquist","F-111","1964",[("allimages","F-111, James Rosenquist"),("allimages","Rosenquist, F-111"),("allimages","F-111 (1964")]),
    ("Tom Wesselmann","Great American Suburban Backyard","1963",[("allimages","Great American Suburban Backyard"),("allimages","Wesselmann, Great American"),("en","Tom_Wesselmann")]),
]
for artiste,oeuvre,annee,cands in targets:
    done=False
    for kind,val in cands:
        try:
            if kind=="allimages":
                files=allimages(val)
                if files:
                    files.sort(key=lambda f:(f["w"] or 0)*(f["h"] or 0),reverse=True)
                    print(f"[{artiste} :: {oeuvre}] allimages '{val}' -> {files[0]['title']} ({files[0]['w']}x{files[0]['h']})", flush=True)
                    print(f"    {files[0]['url'][:100]}", flush=True)
                    done=True; break
                else:
                    print(f"[{artiste} :: {oeuvre}] allimages '{val}' -> 0", flush=True)
            elif kind=="en":
                t,title=en_summary(val)
                if t:
                    print(f"[{artiste} :: {oeuvre}] en '{title}' -> {t[:100]}", flush=True)
                    done=True; break
                else:
                    print(f"[{artiste} :: {oeuvre}] en '{title}' -> non", flush=True)
        except Exception as e:
            print(f"    ERR {e}", flush=True)
        time.sleep(4)
    if not done: print(f"    *** aucun ***", flush=True)
    print(flush=True)
