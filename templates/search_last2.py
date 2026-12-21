"""Cible Wesselmann + Rosenquist F-111 via allimages (noms artiste, oeuvre)."""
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
            last=e; time.sleep(6+i*4)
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

tests = [
    ("Tom Wesselmann","Great American","Wesselmann, Great American"),
    ("Tom Wesselmann","Sex Bomb","Sex Bomb, Wesselmann"),
    ("Tom Wesselmann","Great American Suburban Backyard","Great American Suburban Backyard, Tom Wesselmann"),
    ("James Rosenquist","F-111","F-111, James Rosenquist"),
    ("James Rosenquist","F-111 (1965)","F-111 (1965), James Rosenquist"),
    ("James Rosenquist","F-111 alt","James Rosenquist, F-111"),
]
for artiste,oeuvre,pref in tests:
    try:
        files=allimages(pref)
        print(f"[{artiste} :: {oeuvre}] '{pref}' -> {len(files)}", flush=True)
        for f in files[:5]:
            print(f"    {f['w']}x{f['h']}  {f['title'][:55]}  {f['url'][:55]}", flush=True)
    except Exception as e:
        print(f"[{artiste} :: {oeuvre}] ERR {e}", flush=True)
    time.sleep(5)
