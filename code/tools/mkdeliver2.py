# -*- coding: utf-8 -*-
import os, json
import cv2, numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000
ROOT="/root/oldphoto/out"
SRC={"a":f"{ROOT}/final/light_scratch/a","d":f"{ROOT}/final/light_scratch/d",
     "te_49832035837":f"{ROOT}/final/text_seal/te_49832035837",
     "c_036":f"{ROOT}/show2/c_036","c_050":f"{ROOT}/show2/c_050"}
OUT="/root/oldphoto/out/deliver"
NAME={"a":"01_light_scratch_a","d":"02_light_scratch_d","te_49832035837":"03_text_seal_te49832035837",
      "c_036":"04_crease_c036","c_050":"05_crease_c050"}
DE_THR=3.0
def load(p,f=cv2.IMREAD_COLOR):
    im=cv2.imread(p,f); assert im is not None,p; return im
for k,src in SRC.items():
    od=f"{OUT}/{NAME[k]}"; os.makedirs(od,exist_ok=True)
    g=json.load(open(f"{src}/geom.json")); pad=g.get("pad",[0,0,0,0]); l,t,r,b=pad
    def cp(im):
        h,w=im.shape[:2]; return im[t:h-b,:][:, :w-r] if False else im[t:h-b, l:w-r]
    pre=cp(load(f"{src}/01_pre.png")); fin=cp(load(f"{src}/06_photometric.png"))
    ref=cp(load(f"{src}/06_ref_photometric_pre.png"))       # 预处理+全局光度(参照)
    hard=cp(load(f"{src}/02_mask_hard.png",0))>0; struct=cp(load(f"{src}/05a_mask_struct.png",0))>0
    fp=f"{src}/05c_mask_face.png"; face=(cp(load(fp,0))>0) if os.path.isfile(fp) else np.zeros_like(hard)
    decl=struct|face
    st=np.abs(ref.astype(np.int16)-fin.astype(np.int16)).max(axis=2)>0   # 结构层改动
    de_s=deltaE_ciede2000(rgb2lab(ref.astype(np.float32)/255),rgb2lab(fin.astype(np.float32)/255))
    de_p=deltaE_ciede2000(rgb2lab(pre.astype(np.float32)/255),rgb2lab(ref.astype(np.float32)/255))
    out_st=st&~decl; in_st=st&decl
    ph=json.load(open(f"{src}/photometric.json")); params=ph.get("params",ph)
    # 02 变更图
    base=cv2.cvtColor(cv2.cvtColor(pre,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)//3+170
    v=de_s.copy(); v[~st]=0; vn=(np.clip(v/max(v.max(),1e-6),0,1)*255).astype(np.uint8)
    hm=cv2.applyColorMap(vn,cv2.COLORMAP_TURBO)
    m2=base.copy(); m2[st]=hm[st]
    cv2.putText(m2,f"structural change: {int(st.sum())} px ({st.mean()*100:.2f}%)  max dE00 {de_s[st].max():.1f}",(10,28),0,0.62,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(m2,f"global photometric layer (all px): dE00 p95 {np.percentile(de_p,95):.1f}, max {de_p.max():.1f}",(10,54),0,0.62,(0,0,0),2,cv2.LINE_AA)
    cv2.imwrite(f"{od}/02_change_map.png",m2)
    # 03 审核标记
    aud=cv2.addWeighted(pre,0.72,np.full_like(pre,255),0.28,0)
    low=in_st&(de_s<=DE_THR); mid=in_st&(de_s>DE_THR)&(de_s<=8); high=in_st&(de_s>8)
    aud[low]=(90,200,90); aud[mid]=(0,170,255); aud[high]=(0,0,255); aud[out_st]=(255,0,255)
    regions=[]
    for mask,kind,col in [(high,"high",(0,0,255)),(mid,"mid",(0,140,255)),(out_st,"violation",(255,0,255))]:
        if mask.sum()==0: continue
        d=cv2.dilate(mask.astype(np.uint8)*255,np.ones((3,3),np.uint8))
        n,lb,stt,_=cv2.connectedComponentsWithStats(d,8)
        for i in range(1,n):
            x,y,w,h,area=stt[i]
            if area<40: continue
            cv2.rectangle(aud,(x,y),(x+w,y+h),col,2)
            regions.append(dict(kind=kind,box=[int(v) for v in (x,y,w,h)],px=int(area),
                                dE_max=round(float(de_s[lb==i].max()),2)))
    leg=[("green  dE<=3",(90,200,90)),("orange 3<dE<=8",(0,170,255)),("red dE>8 -> check hallucination",(0,0,255)),("magenta outside declared (must be 0)",(255,0,255))]
    for j,(txt,col) in enumerate(leg):
        cv2.putText(aud,txt,(10,28+24*j),0,0.58,col if j else (0,0,0),2,cv2.LINE_AA)
    cv2.putText(aud,f"flagged regions {len(regions)} / outside-declared {int(out_st.sum())} px",(10,28+24*len(leg)+4),0,0.58,(0,0,0),2,cv2.LINE_AA)
    cv2.imwrite(f"{od}/03_audit_mark.png",aud)
    cv2.imwrite(f"{od}/00_original.png",load(f"{src}/00_orig.png")); cv2.imwrite(f"{od}/01_restored.png",fin)
    rep=json.load(open(f"{src}/report.json"))
    aj=dict(id=k,source=src.split("/out/")[1],declared=rep.get("declared"),
        declared_px=int(decl.sum()), hard_mask_px=int(hard.sum()),
        structural_change_px=int(st.sum()), structural_change_ratio=round(float(st.mean()),4),
        structural_outside_declared_px=int(out_st.sum()),
        structural_dE00_max=round(float(de_s[st].max()),2),
        structural_dE00_p95=round(float(np.percentile(de_s[st],95)),2),
        pixels_over_threshold=int((in_st&(de_s>DE_THR)).sum()),
        global_photometric=dict(declared="applied to every pixel as a constant layer",params=params,
            dE00_p50=round(float(np.percentile(de_p,50)),2), dE00_p95=round(float(np.percentile(de_p,95)),2),
            dE00_max=round(float(de_p.max()),2)),
        dE00_threshold=DE_THR, flagged_region_count=len(regions), flagged_regions=regions[:200],
        audit=dict(ok=bool(rep.get("ok")),outside_changed_px=rep.get("outside_changed_px"),
            de00_outside_p95=rep.get("de00_outside_p95"),de00_inside_p95=rep.get("de00_inside_p95"),
            thresholds=rep.get("thresholds")))
    json.dump(aj,open(f"{od}/audit.json","w"),ensure_ascii=False,indent=2)
    print(NAME[k],"st",int(st.sum()),round(float(st.mean())*100,2),"viol",int(out_st.sum()),"reg",len(regions))
