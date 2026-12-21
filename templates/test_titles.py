import json, urllib.request, pathlib
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def fetch(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def show(label, titles):
    url = f"https://fr.wikipedia.org/w/api.php?action=query&format=json&titles={titles}&prop=pageimages&piprop=original%7Cthumbnail"
    d = fetch(url)
    print(f"\n=== {label}")
    for p in d["query"]["pages"].values():
        pi = p.get("pageimages") or {}
        ok = "OK" if (pi.get("original") or pi.get("thumbnail")) else ("missing" if "missing" in p else "?")
        print(f"  {p.get('title','?')[:50]:50}  {ok}")
    return d

show("1 titre simple", "Marilyn_Diptych")
show("2 titres", "Marilyn_Diptych|Eight_Elvis")
show("avec apostrophe", "Campbell%27s_Soup_Cans")
show("avec exclamation", "Whaam!")
