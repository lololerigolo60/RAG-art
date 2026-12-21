"""Télécharge les 8 images d'œuvre localement (User-Agent requis)."""
import json, time, urllib.request, os, random
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

OEUVRES = [
 {"artiste":"Andy Warhol","oeuvre":"Campbell's Soup Cans","annee":"1962","technique":"huile sur toile (32 toiles)",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Campbell%27s_Soup_Cans_by_Andy_Warhol.jpg","ext":"jpg"},
 {"artiste":"Andy Warhol","oeuvre":"Marilyn Diptych","annee":"1962","technique":"sérigraphie sur toile",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Marilyndiptych.jpg","ext":"jpg"},
 {"artiste":"Andy Warhol","oeuvre":"Eight Elvises","annee":"1963","technique":"peinture acrylique et sérigraphie",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Eight_Elvises.jpg","ext":"jpg"},
 {"artiste":"Roy Lichtenstein","oeuvre":"Whaam!","annee":"1963","technique":"huile sur toile, pointillés Ben-Day",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Whaam!_-_Roy_Lichenstein.jpg","ext":"jpg"},
 {"artiste":"Roy Lichtenstein","oeuvre":"Drowning Girl","annee":"1963","technique":"acrylique sur toile, pointillés Ben-Day",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Drowning_Girl_Thought_Bubble.png","ext":"png"},
 {"artiste":"Robert Indiana","oeuvre":"LOVE","annee":"1964","technique":"céramique émaillée (assemblage)",
  "url":"https://commons.wikimedia.org/wiki/Special:FilePath/Love_by_Robert_Indiana_01.jpg","ext":"jpg"},
 {"artiste":"Richard Hamilton","oeuvre":"Just what is it that makes today's homes so different, so appealing?","annee":"1956","technique":"collage sur bois",
  "url":"https://upload.wikimedia.org/wikipedia/en/f/ff/Hamilton-appealing2.jpg","ext":"jpg"},
 {"artiste":"Claes Oldenburg","oeuvre":"sculpture soft (Gurze and Dash)","annee":"1960s","technique":"sculpture soft (tissu garni)",
  "url":"https://upload.wikimedia.org/wikipedia/commons/2/2b/GurzeandDash.jpg","ext":"jpg"},
]

outdir = r"D:\rag art\templates\images"
os.makedirs(outdir, exist_ok=True)

def slug(s):
    import re
    s = s.replace("Andy Warhol","warhol").replace("Roy Lichtenstein","lichtenstein").replace("Robert Indiana","indiana").replace("Richard Hamilton","hamilton").replace("Claes Oldenburg","oldenburg")
    s = re.sub(r"[^a-z0-9]+","_",s.lower()).strip("_")
    return s

def download(url, path, tries=5):
    last=None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=40) as r:
                data = r.read()
            with open(path,"wb") as f:
                f.write(data)
            return len(data)
        except Exception as e:
            last=e; print(f"      retry{i+1} {e}", flush=True); time.sleep(4+i*3)
    raise last

ok_list=[]
for o in OEUVRES:
    fname = slug(o["oeuvre"]) + "." + o["ext"]
    path = os.path.join(outdir, fname)
    try:
        size = download(o["url"], path)
        print(f"[OK] {o['artiste']} :: {o['oeuvre']} -> {fname} ({size}B)", flush=True)
        o["local_path"]=path
        ok_list.append(o)
    except Exception as e:
        print(f"[KO] {o['artiste']} :: {o['oeuvre']} :: {e}", flush=True)
    time.sleep(2)

json_path = os.path.join(outdir, "manifest.json")
with open(json_path,"w",encoding="utf-8") as f:
    json.dump(ok_list, f, indent=2, ensure_ascii=False)
print(f"\n{len(ok_list)}/{len(OEUVRES)} téléchargées -> {json_path}", flush=True)
