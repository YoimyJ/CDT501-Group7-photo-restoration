#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 HuggingFace datasets-server 取历史照片(CC0);image 字段可能是 base64 或 {src}"""
import base64, json, os, re, sys, urllib.parse, urllib.request

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/122.0"
SRC = [
    ("Mediocreatmybest/Miscellany_of_Australian_Historical_Photography", "CC0-1.0", 6),
    ("gmahia/africa-historical-photos-pd", "CC0-1.0", 6),
]
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/oldphoto/raw/web"
MIN_SIDE = 800


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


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
    os.makedirs(OUT, exist_ok=True)
    rows_out = []
    for ds, lic, want in SRC:
        got, offset = 0, 0
        while got < want and offset < 200:
            q = urllib.parse.urlencode(dict(dataset=ds, config="default", split="train",
                                            offset=offset, length=15))
            d = json.loads(get("https://datasets-server.huggingface.co/rows?" + q))
            rows = d.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", {})
                w, h = wh(row)
                if min(w, h) < MIN_SIDE:
                    continue
                fn = row.get("file_name") or row.get("file") or "img_%03d.jpg" % item.get("row_idx", offset)
                fn = re.sub(r"[^\w.\-]+", "_", str(fn))[:70]
                if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    fn += ".jpg"
                name = ds.split("/")[-1][:14] + "__" + fn
                try:
                    data = payload(row)
                    if not data:
                        continue
                    open(os.path.join(OUT, name), "wb").write(data)
                except Exception as e:
                    print("FAIL", name, e); continue
                got += 1
                rows_out.append((name, ds, lic, str(row.get("URL", ""))[:120], w, h))
                print("OK", name, w, "x", h)
                if got >= want:
                    break
            offset += 15
    with open(os.path.join(OUT, "sources.tsv"), "w") as f:
        f.write("file\tdataset\tlicense\toriginal_url\tw\th\n")
        for r in rows_out:
            f.write("\t".join(map(str, r)) + "\n")
    print("SAVED", len(rows_out))


if __name__ == "__main__":
    main()
