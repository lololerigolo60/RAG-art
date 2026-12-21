"""Récupère les URLs des 2 dernières œuvres."""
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

def file_info(fname):
    u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
         f"&titles=File%3A{urllib.parse.quote(fname)}&prop=imageinfo&iiprop=url|size|mime")
    d = fetch_json(u)
    for p in d["query"]["pages"].values():
        ii=(p.get("imageinfo") or [{}])[0]
        if ii.get("url"):
            return ii["url"].split("?")[0], ii.get("width"), ii.get("height"), ii.get("mime","")
    return None,None,None,None

# Wesselmann Still Life No 20
print("=== Tom Wesselmann ===", flush=True)
u = ("https://en.wikipedia.org/w/api.php?action=query&format=json&titles=Tom_Wesselmann&prop=images&imlimit=50")
d = fetch_json(u)
for im in list(d["query"]["pages"].values())[0].get("images",[]):
    t = im["title"]
    if t.lower().endswith((".jpg",".jpeg",".png")) and "wesselmann.jpg" not in t.lower():
        fname = t.replace("File:","")
        print(f"  candidat: {fname}", flush=True)
        url,w,h,mime = file_info(fname)
        if url:
            print(f"    {w}x{h}  {mime}  {url[:90]}", flush=True)
        time.sleep(3)

time.sleep(4)
print("\n=== James Rosenquist ===", flush=True)
u = ("https://en.wikipedia.org/w/api.php?action=query&format=json&titles=James_Rosenquist&prop=images&imlimit=50")
d = fetch_json(u)
for im in list(d["query"]["pages"].values())[0].get("images",[]):
    t = im["title"]
    if t.lower().endswith((".jpg",".jpeg",".png")) and "rosenquist1" not in t.lower():
        fname = t.replace("File:","")
        print(f"  candidat: {fname}", flush=True)
        url,w,h,mime = file_info(fname)
        if url:
            print(f"    {w}x{h}  {mime}  {url[:90]}", flush=True)
        time.sleep(3)
