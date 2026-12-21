"""Dernière tentative : articles EN des artistes -> images -> sélectionner l'œuvre."""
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

def images_in_article(page):
    u = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
         f"&titles={urllib.parse.quote(page)}&prop=images&imlimit=50")
    d = fetch_json(u)
    pages = list(d["query"]["pages"].values())
    return [im["title"] for im in pages[0].get("images",[]) if im["title"].lower().endswith((".jpg",".jpeg",".png"))]

def file_info(fname):
    u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
         f"&titles=File%3A{urllib.parse.quote(fname)}&prop=imageinfo&iiprop=url|size|mime")
    d = fetch_json(u)
    for p in d["query"]["pages"].values():
        ii=(p.get("imageinfo") or [{}])[0]
        if ii.get("url"):
            return ii["url"].split("?")[0], ii.get("width"), ii.get("height")
    return None,None,None

# Tom Wesselmann : chercher dans l'article
print("=== Tom Wesselmann ===", flush=True)
try:
    imgs = images_in_article("Tom_Wesselmann")
    print(f"  {len(imgs)} image(s)", flush=True)
    for im in imgs[:15]:
        clean = im.replace("File:","").replace("_"," ")
        print(f"    {clean[:60]}", flush=True)
    # Sélectionner les images d'œuvres (pas de portrait, icone, logo)
    skip = ("flag","logo","icon","blue pencil","info","defaut","mondrian","mona lisa")
    candidates = [im for im in imgs if not any(s in im.lower() for s in skip)]
    print(f"  {len(candidates)} candidates", flush=True)
    for c in candidates[:5]:
        url,w,h = file_info(c.replace("File:",""))
        if url: print(f"    {w}x{h}  {c[:55]}  {url[:70]}", flush=True)
        time.sleep(3)
except Exception as e:
    print(f"  ERR {e}", flush=True)

time.sleep(4)
# James Rosenquist
print("\n=== James Rosenquist ===", flush=True)
try:
    imgs = images_in_article("James_Rosenquist")
    print(f"  {len(imgs)} image(s)", flush=True)
    for im in imgs[:15]:
        clean = im.replace("File:","").replace("_"," ")
        print(f"    {clean[:60]}", flush=True)
    skip = ("flag","logo","icon","blue pencil","info","defaut","mondrian","mona lisa")
    candidates = [im for im in imgs if not any(s in im.lower() for s in skip)]
    for c in candidates[:5]:
        url,w,h = file_info(c.replace("File:",""))
        if url: print(f"    {w}x{h}  {c[:55]}  {url[:70]}", flush=True)
        time.sleep(3)
except Exception as e:
    print(f"  ERR {e}", flush=True)
