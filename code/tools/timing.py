import re,csv
O="/root/oldphoto/out/handover"
rows=[]
for c in ["text_seal","group","noface_scene","heavy_damage","light_scratch"]:
    times={}; total=0.0
    for line in open(f"/root/oldphoto/logs/fin_{c}.log",encoding="utf-8",errors="ignore"):
        m=re.match(r"\[(\w+)\.py\] ([\d.]+)s",line)
        if m: times[m.group(1)]=float(m.group(2))
        m2=re.match(r"TOTAL ([\d.]+)s",line)
        if m2: total=float(m2.group(1))
    d={"category":c,"n_images":5,"total_s":round(total,1),"per_image_s":round(total/5,2)}
    d.update({k:v for k,v in times.items()})
    rows.append(d)
fields=["category","n_images","total_s","per_image_s","prep_mask","step2_mask","step3_gate","step4_repair","step4b_face","step5_photometric","step6_audit"]
with open(f"{O}/timing.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print(open(f"{O}/timing.csv").read())
