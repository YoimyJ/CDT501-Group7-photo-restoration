# -*- coding: utf-8 -*-
import os,json,csv,glob
import cv2,numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
R="/root/oldphoto/out"; O="/root/oldphoto/out/handover"; os.makedirs(O,exist_ok=True)
rows=[]
sets=[("final",d) for d in ["text_seal","group","noface_scene","heavy_damage","light_scratch"]]+[("show2","show2")]
for tag,d in sets:
    base=f"{R}/{d}" if tag=="show2" else f"{R}/final/{d}"
    for pid in sorted(os.listdir(base)):
        p=f"{base}/{pid}"
        if not os.path.isfile(f"{p}/report.json"): continue
        rep=json.load(open(f"{p}/report.json"))
        g=json.load(open(f"{p}/geom.json")); pl,pt,pr,pb=g.get("pad",[0,0,0,0])
        pre=cv2.imread(f"{p}/01_pre.png"); fin=cv2.imread(f"{p}/06_photometric.png")
        struct=cv2.imread(f"{p}/05a_mask_struct.png",0)>0
        fp=f"{p}/05c_mask_face.png"; face=(cv2.imread(fp,0)>0) if os.path.isfile(fp) else np.zeros_like(struct)
        decl=struct|face
        ps=psnr(pre,fin,data_range=255); ss=ssim(pre,fin,channel_axis=2,data_range=255)
        ps_in=psnr(pre[decl],fin[decl],data_range=255) if decl.sum()>10 else float("nan")
        f=json.load(open(f"{p}/face.json")) if os.path.isfile(f"{p}/face.json") else {}
        rows.append(dict(image=pid,category=d,work_px=int(pre.shape[0]*pre.shape[1]),
            declared=rep.get("declared"),declared_px=rep.get("declared_px"),
            changed_px=rep.get("changed_ratio",0) and int(round(rep["changed_ratio"]*pre.shape[0]*pre.shape[1])),
            changed_ratio=rep.get("changed_ratio"),outside_changed_px=rep.get("outside_changed_px"),
            de00_outside_p95=rep.get("de00_outside_p95"),de00_inside_p95=rep.get("de00_inside_p95"),
            ok=rep.get("ok"),psnr_vs_pre=round(ps,2),ssim_vs_pre=round(ss,4),psnr_vs_pre_declared=round(ps_in,2) if decl.sum()>10 else "",
            faces=int(f.get("faces",0) or 0),faces_applied=int(f.get("applied",0) or 0),
            face_cos_min=min([x["cosine"] for x in (f.get("items") or []) if x.get("applied")] or [0]) if f else ""))
with open(f"{O}/per_image.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("per_image",len(rows))
