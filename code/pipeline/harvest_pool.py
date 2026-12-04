#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓一个候选图片池(CC0),供后续自动分类挑选。
用法: python harvest_pool.py /root/oldphoto/raw/pool --want 60
"""
import base64, json, os, re, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/122.0"}
SRC = [
    "Mediocreatmybest/Miscellany_of_Australian_Historical_Photography",
    "gmahia/africa-historical-photos-pd",
]
MIN_SIDE = 900
MAX_BYTES = 12 * 1024 * 1024


def get(url, timeout=90, tries=4):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e; time.sleep(2 + 3 * i)
    raise last


def rows(ds, offset, length=10):
    q = urllib.parse.urlencode(dict(dataset=ds, config="default", split="train",
                                    offset=offset, length=length))
    return json.loads(get("https://datasets-server.huggingface.co/rows?" + q)).get("rows", [])


def wh(row):
    for a, b in (("WIDTH", "HEIGHT"), ("width", "height")):
        if a in row and b in row:
            try:
                return int(row[a]), int(row[b])
            except Exception:
                pass
    img = row.get("image")
    if isinstance(img, dict):
        return int(img.get("width") or 0), int(img.get("height") or 0)
    return 0, 0


def payload(row):
    img = row.get("image")
    if isinstance(img, dict) and img.get("src"):
        return get(img["src"])
    if isinstance(img, str) and len(img) > 100:
        return base64.b64decode(img)
    return None


def main():
    out = sys.argv[1]
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    os.makedirs(out, exist_ok=True)
    recs, seen, got = [], set(), 0
    per = max(1, want // len(SRC))
    for ds in SRC:
        offset, got_ds = 0, 0
        while got_ds < per and offset < 600:
            try:
                rs = rows(ds, offset)
            except Exception as e:
                print("ROWS FAIL", ds, offset, e); break
            if not rs:
                break
            for item in rs:
                row = item.get("row", {})
                w, h = wh(row)
                if min(w, h) < MIN_SIDE:
                    continue
                fn = row.get("file_name") or row.get("file") or "r%05d" % item.get("row_idx", offset)
                fn = re.sub(r"[^\w.\-]+", "_", str(fn))[:60]
                name = ds.split("/")[-1][:10] + "__" + fn
                if not name.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
                    name += ".jpg"
                if name in seen:
                    continue
                try:
                    data = payload(row)
                except Exception as e:
                    print("IMG FAIL", name, e); continue
                if not data or len(data) > MAX_BYTES:
                    continue
                open(os.path.join(out, name), "wb").write(data)
                seen.add(name); got += 1; got_ds += 1
                recs.append((name, ds, "CC0-1.0", str(row.get("URL", ""))[:120], w, h))
                print("OK", name, w, "x", h, len(data) // 1024, "KB")
                if got_ds >= per:
                    break
            offset += len(rs)
    with open(os.path.join(out, "sources.tsv"), "w") as f:
        f.write("file\tdataset\tlicense\toriginal_url\tw\th\n")
        for r in recs:
            f.write("\t".join(map(str, r)) + "\n")
    print("TOTAL", got)


if __name__ == "__main__":
    main()
