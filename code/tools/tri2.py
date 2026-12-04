import os,cv2,numpy as np,json
R="/root/oldphoto/out/show2"; O="/root/oldphoto/out/tri"; os.makedirs(O,exist_ok=True)
ids=["c_050","c_095","c_036","c_046","c_035","c_091"]
H=900
def crop_pad(im,pad):
    l,t,r,b=pad; h,w=im.shape[:2]
    return im[t:h-b, l:w-r]
def fit(im,label,bgr):
    im=cv2.resize(im,(int(im.shape[1]*H/im.shape[0]),H),interpolation=cv2.INTER_AREA).copy()
    cv2.rectangle(im,(0,0),(im.shape[1],46),bgr,-1)
    sc=0.72 if len(label)>28 else 0.85
    cv2.putText(im,label,(10,33),cv2.FONT_HERSHEY_SIMPLEX,sc,(255,255,255),2,cv2.LINE_AA)
    return im
for i in ids:
    g=json.load(open(f"{R}/{i}/geom.json")); pad=g.get("pad",[0,0,0,0])
    pre=crop_pad(cv2.imread(f"{R}/{i}/01_pre.png"),pad)
    hard=crop_pad(cv2.imread(f"{R}/{i}/02_mask_hard.png",0),pad)
    fp=f"{R}/{i}/05c_mask_face.png"
    fb=crop_pad(cv2.imread(fp,0),pad) if os.path.isfile(fp) else None
    fin=crop_pad(cv2.imread(f"{R}/{i}/06_photometric.png"),pad)
    cov=float((hard>0).mean())
    m=pre.copy(); m[hard>0]=cv2.addWeighted(pre,0.35,np.full_like(pre,(0,0,255)),0.65,0)[hard>0]
    if fb is not None and fb.shape==m.shape[:2]:
        c,_=cv2.findContours((fb>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m,c,-1,(0,200,0),3,cv2.LINE_AA)
    b1=fit(pre,"Original",(75,75,75))
    b2=fit(m,f"Mask {cov*100:.1f}%  green=facebox",(25,25,150))
    b3=fit(fin,"Restored (MCR-A)",(35,105,35))
    gp=np.full((H,12,3),255,np.uint8)
    cv2.imwrite(f"{O}/{i}.jpg",np.hstack([b1,gp,b2,gp,b3]),[cv2.IMWRITE_JPEG_QUALITY,92])
    print(i,pre.shape,cov)
