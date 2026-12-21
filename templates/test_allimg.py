import json, urllib.request
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}
u = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
     "&list=allimages&aiprefix=Whaam&ailimit=5&aiprop=url|size|mime|width|height")
req = urllib.request.Request(u, headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as r:
    raw = r.read().decode("utf-8")
print(raw[:2000])
