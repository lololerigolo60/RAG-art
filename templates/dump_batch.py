import json, urllib.request, pathlib
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}
titles = "Campbell's_Soup_Cans|Marilyn_Diptych|Eight_Elvis|Whaam!|Drowning_Girl|Claes_Oldenburg|James_Rosenquist|Robert_Indiana|Richard_Hamilton_(artist)|Tom_Wesselmann"
url = f"https://fr.wikipedia.org/w/api.php?action=query&format=json&titles={titles}&prop=pageimages&piprop=original%7Cthumbnail"
req = urllib.request.Request(url, headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as r:
    raw = r.read().decode("utf-8")
pathlib.Path(r"D:\rag art\templates\batch_dump.json").write_text(raw, encoding="utf-8")
print(f"taille: {len(raw)}")
# Count pageimages present
d = json.loads(raw)
pages = list(d["query"]["pages"].values())
print(f"pages: {len(pages)}")
for p in pages:
    pi = p.get("pageimages") or {}
    print(f"  {p.get('title','?')[:60]:60}  orig={'original' in pi}  thumb={'thumbnail' in pi}")
