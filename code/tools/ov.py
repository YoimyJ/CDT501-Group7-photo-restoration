import os,cv2,numpy as np,json
D="/root/oldphoto/out/deliver"; rows=[]
ids=sorted(os.listdir(D))
H=300
def th(p,h=H):
    im=cv2.imread(p); k=h/im.shape[0]; im=cv2.resize(im,(int(im.shape[1]*k),h))
    return im
for i in ids:
    cells=[]
    for f,t in [("00_original.png","original"),("01_restored.png","restored"),("03_audit_mark.png","audit")]:
        c=th(f"{D}/{i}/{f}")
        c=cv2.copyMakeBorder(c,24,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
        cv2.putText(c,os.path.basename(i)[:26]+"  "+t,(5,18),0,0.48,(30,30,30),1,cv2.LINE_AA)
        cells.append(c)
    w=max(c.shape[1] for c in cells)
    cells=[cv2.copyMakeBorder(c,0,0,0,w-c.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for c in cells]
    rows.append(np.hstack(cells+[np.full((H+24,10,3),255,np.uint8)]))
W=max(r.shape[1] for r in rows)
rows=[cv2.copyMakeBorder(r,0,10,0,W-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in rows]
cv2.imwrite(f"{D}/00_overview.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
print("ok",W)
