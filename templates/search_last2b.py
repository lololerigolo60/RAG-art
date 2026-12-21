"""Retrouve via allimages les 2 dernières oeuvres (préfixes courts)."""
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
    ("Tom Wesselmann","Still Life No. 20","1962",
     ["Still Life -20","Still Life, 20","Still Life - 20","'Still Life"]),
    ("James Rosenquist","Bowling Ball Eclipse","1960s",
     ["Bowling Ball Eclipse","Bowling Ball Eclipse,","James Rosenquist, Bowling"]),
]
for artiste,oeuvre,annee,prefixes in tests:
    done=False
    for pref in prefixes:
        try:
            files=allimages(pref)
            print(f"[{artiste} :: {oeuvre}] '{pref}' -> {len(files)}", flush=True)
            for f in files[:5]:
                print(f"    {f['w']}x{f['h']}  {f['title'][:55]}  {f['url'][:55]}", flush=True)
            if files:
                files.sort(key=lambda f:(f["w"] or 0)*(f["h"] or 0),reverse=True)
                print(f"    ** RETENU: {files[0]['title']} ({files[0]['w']}x{files[0]['h']})", flush=True)
                print(f"       {files[0]['url'][:100]}", flush=True)
                done=True; break
        except Exception as e:
            print(f"    ERR {e}", flush=True)
        time.sleep(4)
    if not done: print("    *** aucun ***", flush=True)
    print(flush=True)
