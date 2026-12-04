# -*- coding: utf-8 -*-
import os,json,cv2,numpy as np
from skimage.color import rgb2lab,deltaE_ciede2000
ROOT="/root/oldphoto/out"; D=f"{ROOT}/deliver"
SRC={"01_light_scratch_a":f"{ROOT}/final/light_scratch/a","02_light_scratch_d":f"{ROOT}/final/light_scratch/d",
 "03_text_seal_te49832035837":f"{ROOT}/final/text_seal/te_49832035837",
 "04_crease_c036":f"{ROOT}/show2/c_036","05_crease_c050":f"{ROOT}/show2/c_050"}
THR,THR2=3.0,8.0
def head(img,lines,bar=False,pad=10):
    if img.shape[1]<760:
        k=760/img.shape[1]; img=cv2.resize(img,(760,int(img.shape[0]*k)),interpolation=cv2.INTER_CUBIC)
    w=img.shape[1]; sc=min(0.58,max(0.30,w/1700)); lh=int(26*lh_scale) if False else int(np.ceil(30*sc))+12
    h=pad*2+lh*len(lines)+(24 if bar else 0)
    hd=np.full((h,w,3),255,np.uint8)
    for i,t in enumerate(lines):
        cv2.putText(hd,t,(10,pad+int(lh*0.72)+i*lh),0,sc,(35,35,35),1,cv2.LINE_AA)
    if bar:
        y0=h-20; x0=10; x1=w-10
        for x in range(x0,x1):
            v=(x-x0)/(x1-x0); c=cv2.applyColorMap(np.array([[int(255*v)]],np.uint8),cv2.COLORMAP_TURBO)[0,0]
            cv2.line(hd,(x,y0),(x,y0+10),(int(c[0]),int(c[1]),int(c[2])),1)
        cv2.putText(hd,"low",(x0,y0-4),0,sc*0.8,(70,70,70),1); cv2.putText(hd,"dE00 high",(x1-80,y0-4),0,sc*0.8,(70,70,70),1)
    return np.vstack([hd,img])
for name,src in SRC.items():
    od=f"{D}/{name}"
    g=json.load(open(f"{src}/geom.json")); pl,pt,pr,pb=g.get("pad",[0,0,0,0])
    cp=lambda im: im[pt:im.shape[0]-pb, pl:im.shape[1]-pr]
    pre=cp(cv2.imread(f"{src}/01_pre.png")); fin=cp(cv2.imread(f"{src}/06_photometric.png"))
    ref=cp(cv2.imread(f"{src}/06_ref_photometric_pre.png"))
    struct=cp(cv2.imread(f"{src}/05a_mask_struct.png",0))>0
    fp=f"{src}/05c_mask_face.png"; face=(cp(cv2.imread(fp,0))>0) if os.path.isfile(fp) else np.zeros_like(struct)
    decl=struct|face
    st=np.abs(ref.astype(np.int16)-fin.astype(np.int16)).max(axis=2)>0
    de=deltaE_ciede2000(rgb2lab(ref.astype(np.float32)/255),rgb2lab(fin.astype(np.float32)/255))
    out=st&~decl; ins=st&decl
    ph=json.load(open(f"{src}/photometric.json"))
    base=cv2.cvtColor(cv2.cvtColor(pre,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
    base=(base*0.45+115).astype(np.uint8)
    v=np.clip(de/12.0,0,1); v[~st]=0
    hm=cv2.applyColorMap((v*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    m=base.copy(); m[st]=hm[st]
    L=[f"Change map  |  modified {int(st.sum())} px ({st.mean()*100:.2f}%)  max dE00 {de[st].max():.1f}  p95 {np.percentile(de[st],95):.1f}",
       "Global layer on all pixels: WB/gamma/contrast/sharpen constants (see audit.json)",
       f"Outside declared region: {int(out.sum())} px (must be 0)"]
    cv2.imwrite(f"{od}/02_change_map.png",head(m,L,bar=True))
    aud=pre.copy()
    low=ins&(de<=THR); mid=ins&(de>THR)&(de<=THR2); high=ins&(de>THR2)
    aud[low]=(70,195,70); aud[mid]=(0,165,255); aud[high]=(0,0,255)
    if out.sum(): aud[out]=(255,0,255)
    regs=[]
    for mask,kind,col in [(high,"dE>8",(0,0,255)),(mid,"3<dE<=8",(0,140,255))]:
        if not mask.any(): continue
        mm=cv2.dilate(mask.astype(np.uint8)*255,np.ones((7,7),np.uint8))
        n,lb,stt,_=cv2.connectedComponentsWithStats(mm,8)
        for i in range(1,n):
            x,y,w,h,ar=stt[i]
            if ar<300: continue
            cv2.rectangle(aud,(x,y),(x+w,y+h),col,1)
            regs.append(dict(kind=kind,box=[int(x),int(y),int(w),int(h)],px=int(ar),dE_max=round(float(de[lb==i].max()),2)))
    ok=json.load(open(f"{src}/report.json"))["ok"]
    L=[f"Audit mark  |  flagged >dE00 {THR}: {int((ins&(de>THR)).sum())} px in {len(regs)} boxes",
       "green dE<=3 (kept)   orange 3-8   red >8 (review hallucination)   magenta outside declared",
       f"outside declared {int(out.sum())} px    declared {int(decl.sum())} px    auditor ok={ok}"]
    cv2.imwrite(f"{od}/03_audit_mark.png",head(aud,L))
    aj=json.load(open(f"{od}/audit.json")); aj["flagged_region_count"]=len(regs); aj["flagged_regions"]=regs[:200]
    aj["change_map_saturation_dE00"]=12.0; json.dump(aj,open(f"{od}/audit.json","w"),ensure_ascii=False,indent=2)
    print(name,len(regs),int(out.sum()))
