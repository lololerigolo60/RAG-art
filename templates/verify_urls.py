"""Vérifie (HEAD) toutes les URLs candidates + cherche 2 oeuvres complémentaires
pour atteindre 10. Écrit la liste finale."""
import json, time, urllib.request, urllib.parse, random, pathlib
HEADERS = {"User-Agent": "ArtRAG-bot/1.0 (art-history-research; local)"}

CANDIDATES = [
 ("Andy Warhol","Campbell's Soup Cans","1962","https://thumb.wikimedia.org/wikipedia/commons/thumb/0/07/Andy_Warhol_Campbell%27s_Soup_Cans_%28MoMA_-_New_York%29.jpg/1280px-Andy_Warhol_Campbell%27s_Soup_Cans_%28MoMA_-_New_York%29.jpg"),
 ("Andy Warhol","Marilyn Diptych","1962","https://thumb.wikimedia.org/wikipedia/en/thumb/8/87/Marilyndiptych.jpg/1280px-Marilyndiptych.jpg"),
 ("Andy Warhol","Eight Elvises","1963","https://thumb.wikimedia.org/wikipedia/en/thumb/b/be/Eight_Elvises.jpg/1280px-Eight_Elvises.jpg"),
 ("Roy Lichtenstein","Whaam!","1963","https://upload.wikimedia.org/wikipedia/commons/d/da/Whaam!_-_Roy_Lichenstein.jpg"),
 ("Roy Lichtenstein","Drowning Girl","1963","https://upload.wikimedia.org/wikipedia/commons/b/be/Drowning_Girl_Thought_Bubble.png"),
 ("Robert Indiana","LOVE (1964)","1964","https://upload.wikimedia.org/wikipedia/commons/thumb/2/25/Love_by_Robert_Indiana_01.jpg/1280px-Love_by_Robert_Indiana_01.jpg"),
 ("Richard Hamilton","Just what is it that makes today's homes so different, so appealing?","1956","https://upload.wikimedia.org/wikipedia/en/f/ff/Hamilton-appealing2.jpg"),
 ("Claes Oldenburg","soft sculpture (Gurze and Dash)","1960s","https://upload.wikimedia.org/wikipedia/commons/2/2b/GurzeandDash.jpg"),
]

def head_ok(url):
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status==200, r.headers.get("Content-Type",""), r.headers.get("Content-Length","")
    except Exception as e:
        return False, str(e), ""

print("=== Vérification HEAD des URLs ===")
final=[]
for a,o,n,u in CANDIDATES:
    ok,ct,cl = head_ok(u)
    print(f"  [{'OK' if ok else 'KO'}] {a} :: {o}  ({ct}, {cl}B)")
    if ok:
        final.append({"artiste":a,"oeuvre":o,"annee":n,"url":u})
    time.sleep(1)

pathlib.Path(r"D:\rag art\templates\pop_art_oeuvres_final.json").write_text(
    json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n{len(final)} URL valides -> pop_art_oeuvres_final.json")
