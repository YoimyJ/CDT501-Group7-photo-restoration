import os,cv2,numpy as np,math
R="/root/oldphoto/raw/cyburn"; ids=sorted(os.listdir(R))
cell=[]
for d in ids:
    im=cv2.imread(f"{R}/{d}")
    if im is None: continue
    h=300; w=int(im.shape[1]*h/im.shape[0])
    im=cv2.resize(im,(min(w,300),h)) if w>300 else cv2.resize(im,(w,h))
    im=cv2.resize(im,(300,h)) if im.shape[1]!=300 else im
    im=cv2.copyMakeBorder(im,0,26,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    cv2.putText(im,d[2:5],(4,20),0,0.55,(0,0,0),1)
    cell.append(im)
NC=8; rows=[]
for i in range(0,len(cell),NC):
    chunk=cell[i:i+NC]
    rows.append(np.hstack(chunk+[np.full_like(chunk[0],255)]*(NC-len(chunk))))
cv2.imwrite("/root/oldphoto/out/cy_sheet.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,85])
print(len(cell))
