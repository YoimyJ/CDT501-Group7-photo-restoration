import json,os,glob,cv2,numpy as np
W="/root/oldphoto/work/pool2"; OUT="/root/oldphoto/out/rank4"; os.makedirs(OUT,exist_ok=True)
rows=[]
for d in sorted(os.listdir(W)):
    p=f"{W}/{d}/mask_stats.json"
    if not os.path.isfile(p): continue
    s=json.load(open(p)); g=json.load(open(f"{W}/{d}/geom.json"))
    im=cv2.imread(f"{W}/{d}/01_pre.png",0)
    blur=cv2.Laplacian(im,cv2.CV_64F).var()
    rows.append(dict(id=d,cov=s["cov_defect"],covb=s["cov_blur"],area=s["largest_hole_area"],
      side=s["largest_hole_side"],ncomp=s["n_components"],tier=s["tier"],blur=round(blur,1),sigma=s["noise_sigma"]))
rows.sort(key=lambda r:(-r["cov"]))
json.dump(rows,open(f"{OUT}/r4.json","w"),indent=1)
for r in rows[:30]: print(r["id"][:44],r["tier"],r["cov"],r["covb"],r["side"],r["ncomp"],r["blur"])
# sheet: pre | overlay
top=rows[:24]
def cell(p): 
    im=cv2.imread(p); h=360; w=int(im.shape[1]*h/im.shape[0]); return cv2.resize(im,(w,h))
H=360; cellw=[]
for r in top:
    a=cell(f"{W}/{r['id']}/01_pre.png"); b=cell(f"{W}/{r['id']}/04_overlay.png")
    cv2.putText(a,f"{r['id'][14:24]} cov{r['cov']:.2f}",(4,18),0,0.5,(0,0,255),1)
    cellw.append(np.hstack([a,b]))
cw=max(c.shape[1] for c in cellw); cw=cw//2*2
pad=[cv2.copyMakeBorder(c,0,0,0,cw-c.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for c in cellw]
NC=3; rowsimg=[]
while pad: rowsimg.append(np.hstack(pad[:NC]) if len(pad)>=NC else np.hstack(pad+[np.full_like(pad[0],255)]*(NC-len(pad)))); pad=pad[NC:]
cv2.imwrite(f"{OUT}/sheet4.jpg",np.vstack(rowsimg),[cv2.IMWRITE_JPEG_QUALITY,88])
print("sheet",f"{OUT}/sheet4.jpg")
