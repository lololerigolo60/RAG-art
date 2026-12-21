import json, urllib.request, pathlib
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}
title = "Campbell's_Soup_Cans"
url = ("https://fr.wikipedia.org/w/api.php?action=query&format=json"
       f"&titles={title}&prop=pageimages&piprop=original|thumbnail&piwidth=1280")
req = urllib.request.Request(url, headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as r:
    raw = r.read().decode("utf-8")
pathlib.Path(r"D:\rag art\templates\raw_dump.json").write_text(raw, encoding="utf-8")
print(raw[:2500])
