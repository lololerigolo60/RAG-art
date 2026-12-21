import json, urllib.request
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}
url = "https://fr.wikipedia.org/w/api.php?action=query&format=json&titles=Marilyn_Diptych&prop=pageimages&piprop=original%7Cthumbnail"
req = urllib.request.Request(url, headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as r:
    raw = r.read().decode("utf-8")
print(raw)
