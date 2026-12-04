import os,glob,json,subprocess,sys,concurrent.futures as cf
SRC="/root/oldphoto/raw/pool2"; W="/root/oldphoto/work/pool2"; PY="/root/oldphoto/venv/bin/python"
os.makedirs(W,exist_ok=True)
imgs=[p for p in sorted(glob.glob(f"{SRC}/*")) if p.lower().endswith((".jpg",".png"))]
def one(p):
    pid=os.path.splitext(os.path.basename(p))[0]; d=f"{W}/{pid}"
    if os.path.isfile(f"{d}/02_mask_hard.png"): return pid
    os.makedirs(d,exist_ok=True)
    try:
        subprocess.run([PY,"/root/oldphoto/pipeline/prep_mask.py","--in",p,"--out",d],check=True,capture_output=True)
        subprocess.run([PY,"/root/oldphoto/pipeline/step2_mask.py","--root",d],check=True,capture_output=True)
    except Exception as e: return "FAIL "+pid
    return pid
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(one, imgs): pass
print("done", len(imgs))
