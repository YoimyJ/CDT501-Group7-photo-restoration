import json,os,urllib.request
D="cyburn/qwen_edit_photo_restore_v1.0-dataset"; OUT="/root/oldphoto/raw/cyburn"; os.makedirs(OUT,exist_ok=True)
rows=[]
for off in (0,100):
    u=f"https://datasets-server.huggingface.co/rows?dataset={D}&config=default&split=train&offset={off}&length=100"
    rows+=json.load(urllib.request.urlopen(u,timeout=60))["rows"]
print("rows",len(rows))
n=0
for r in rows:
    rr=r["row"]; lab=rr["label"]; src=rr["image"]["src"]
    if int(lab)!=0: continue
    p=f"{OUT}/c_{r['row_idx']:03d}.jpg"
    if os.path.isfile(p): n+=1; continue
    try:
        req=urllib.request.Request(src,headers={"User-Agent":"Mozilla/5.0"})
        data=urllib.request.urlopen(req,timeout=60).read()
        open(p,"wb").write(data); n+=1
    except Exception as e: print("fail",r["row_idx"],e)
print("control imgs",n)
