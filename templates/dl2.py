import urllib.request, json, os, time
HEADERS={"User-Agent":"ArtRAG-bot/1.0 (research)"}
outdir=r"D:\rag art\templates\images"
os.makedirs(outdir,exist_ok=True)
jobs=[
 ("marilyn_diptych.jpg","https://upload.wikimedia.org/wikipedia/en/8/87/Marilyndiptych.jpg"),
 ("eight_elvises.jpg","https://upload.wikimedia.org/wikipedia/en/b/be/Eight_Elvises.jpg"),
]
def dl(url,path,tries=6):
    last=None
    for i in range(tries):
        try:
            req=urllib.request.Request(url,headers=HEADERS)
            with urllib.request.urlopen(req,timeout=40) as r: data=r.read()
            open(path,"wb").write(data)
            return len(data)
        except Exception as e:
            last=e; print("  retry",i+1,e,flush=True); time.sleep(8+i*6)
    raise last
for name,url in jobs:
    p=os.path.join(outdir,name)
    try:
        s=dl(url,p); print("[OK]",name,s,"B",flush=True)
    except Exception as e:
        print("[KO]",name,e,flush=True)
    time.sleep(6)
print("DONE",flush=True)
