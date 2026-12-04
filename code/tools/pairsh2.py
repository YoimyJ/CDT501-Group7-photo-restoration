import os,cv2,numpy as np,json
R="/root/oldphoto/out/show2"; OUT="/root/oldphoto/out/show2"
ids=sorted(os.listdir(R))
rows=[]
for i in ids:
    a=cv2.imread(f"{R}/{i}/01_pre.png"); b=cv2.imread(f"{R}/{i}/07_final.png")
    h=460
    a=cv2.resize(a,(int(a.shape[1]*h/a.shape[0]),h)); b=cv2.resize(b,(int(b.shape[1]*h/b.shape[0]),h))
    c=np.hstack([a,np.full((h,12,3),255,np.uint8),b])
    cv2.putText(c,f"{i[14:]}  audit {json.load(open(f'{R}/{i}/report.json'))['ok']}",(6,26),0,0.7,(0,0,255),2)
    rows.append(c)
w=max(c.shape[1] for c in rows)
rows=[cv2.copyMakeBorder(c,0,8,0,w-c.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for c in rows]
cv2.imwrite(f"{OUT}/pairs_show1.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
print(len(rows))
