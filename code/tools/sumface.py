import json, os, glob
rows=[]
for cat in sorted(os.listdir("/root/oldphoto/out/eval_face")):
    for d in sorted(glob.glob(f"/root/oldphoto/out/eval_face/{cat}/*")):
        rp, fp = f"{d}/report.json", f"{d}/face.json"
        if not os.path.isfile(rp): continue
        r=json.load(open(rp)); f=json.load(open(fp)) if os.path.isfile(fp) else {}
        cs=[it["cosine"] for it in f.get("items",[]) if it.get("cosine") is not None]
        rows.append((cat, os.path.basename(d), f.get("faces",0), f.get("applied",0),
                     min(cs) if cs else None, r.get("outside_changed_px"), r.get("outside_mask_changed_px"),
                     r.get("de00_outside_p95"), r.get("declared"), r.get("ok")))
print("cat\tid\tfaces\tapplied\tcos_min\tout_px\tout_mask_px\tde_p95\tdeclared\tok")
for r in rows: print("\t".join("" if x is None else str(x) for x in r))
print("TOTAL", len(rows), "PASS", sum(1 for r in rows if r[-1]))
