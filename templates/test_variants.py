import json, urllib.request
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

def fetch(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

# Sans piprop
url = "https://fr.wikipedia.org/w/api.php?action=query&format=json&titles=Marilyn_Diptych&prop=pageimages"
print("Sans piprop:")
print(json.dumps(fetch(url), indent=2, ensure_ascii=False))
print()

# Avec only=original
url2 = "https://fr.wikipedia.org/w/api.php?action=query&format=json&titles=Marilyn_Diptych&prop=pageimages&pionly=original"
print("pionly=original:")
print(json.dumps(fetch(url2), indent=2, ensure_ascii=False))
print()

# Avec pages=1 pour une page
url3 = "https://fr.wikipedia.org/w/api.php?action=query&format=json&titles=Marilyn_Diptych&prop=pageimages&pithumbsize=640"
print("pithumbsize=640:")
print(json.dumps(fetch(url3), indent=2, ensure_ascii=False))
