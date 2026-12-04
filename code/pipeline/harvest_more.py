#!/usr/bin/env python3
import os, sys, re
sys.path.insert(0, "/root/oldphoto/pipeline")
import harvest_pool as hp
DST = sys.argv[1]; WANT = int(sys.argv[2]); DS = "Mediocreatmybest/Miscellany_of_Australian_Historical_Photography"
os.makedirs(DST, exist_ok=True)
got = 0; recs = []; seen = set(os.listdir("/root/oldphoto/raw/pool"))
off = 0
while got < WANT and off < 1200:
    try: rs = hp.rows(DS, off, 100)
    except Exception as e:
        print("ROWS FAIL", off, e); break
    if not rs: break
    for it in rs:
        row = it.get("row", {})
        w, h = hp.wh(row)
        if min(w, h) < 900: continue
        fn = row.get("file_name") or row.get("file") or "r%05d" % it.get("row_idx", off)
        fn = re.sub(r"[^\w.\-]+", "_", str(fn))[:60]
        name = "Miscellany__" + fn
        if not name.lower().endswith((".jpg", ".jpeg", ".png")): name += ".jpg"
        if name in seen: continue
        try: data = hp.payload(row)
        except Exception: continue
        if not data or len(data) > 12 * 1024 * 1024: continue
        open(os.path.join(DST, name), "wb").write(data)
        seen.add(name); got += 1; recs.append((name, w, h))
        if got >= WANT: break
    off += len(rs)
    print("progress", off, got, flush=True)
open(os.path.join(DST, "sources.tsv"), "w").write("file\tw\th\n" + "\n".join(f"{a}\t{b}\t{c}" for a, b, c in recs))
print("TOTAL", got)
