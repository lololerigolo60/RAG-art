import urllib.request, json, time

def rest_summary(page):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page}"
    h={"User-Agent":"ArtRAG-bot/1.0 (research)"}
    for i in range(5):
        try:
            req=urllib.request.Request(url,headers=h)
            d=json.load(urllib.request.urlopen(req,timeout=20))
            th=d.get("thumbnail",{}).get("source")
            orig=d.get("originalimage",{}).get("source")
            return th,orig
        except Exception as e:
            print("  retry",i+1,e,flush=True); time.sleep(8+i*6)
    return None,None

for p in ["Marilyn_Diptych","Eight_Elvises","Marilyn_Monroe_Diptych","Warhol_Marilyn_Diptych"]:
    print("==",p,flush=True)
    th,orig=rest_summary(p)
    print("  thumb:",th,flush=True)
    print("  orig :",orig,flush=True)
    time.sleep(4)
