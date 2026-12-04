#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 Wikimedia Commons 公有领域类目抓图,记录许可与来源

用法: python fetch_commons.py --cat "Chinese public domain photographs" --limit 6 --out <目录>
"""
import argparse, json, os, re, sys, urllib.parse, urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "oldphoto-research/0.1 (academic use)"


def api(params):
    params["format"] = "json"
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def strip_tags(s):
    return re.sub(r"<[^>]+>", "", s or "").strip().replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="Chinese public domain photographs")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    got, cont = [], {}
    while len(got) < a.limit:
        p = dict(action="query", generator="categorymembers",
                 gcmtitle="Category:" + a.cat, gcmtype="file",
                 gcmlimit="20", prop="imageinfo",
                 iiprop="url|size|extmetadata", iiurlwidth="1400")
        p.update(cont)
        d = api(p)
        pages = d.get("query", {}).get("pages", {})
        if not pages:
            break
        for _, pg in pages.items():
            ii = pg.get("imageinfo", [{}])[0]
            md = ii.get("extmetadata", {})
            lic = strip_tags(md.get("LicenseShortName", {}).get("value", ""))
            if not re.search(r"public domain|PD|CC0", lic, re.I):
                continue
            w, h = ii.get("width", 0), ii.get("height", 0)
            if min(w, h) < 700:
                continue
            url = ii.get("thumburl") or ii.get("url")
            title = pg.get("title", "").replace("File:", "")
            ext = os.path.splitext(title)[1].lower() or ".jpg"
            name = re.sub(r"[^\w\u4e00-\u9fa5\-]+", "_", os.path.splitext(title)[0])[:60] + ext
            got.append(dict(name=name, url=url, license=lic, w=w, h=h,
                            page=ii.get("descriptionurl", ""), artist=strip_tags(
                                md.get("Artist", {}).get("value", ""))[:40],
                            date=strip_tags(md.get("DateTimeOriginal", {}).get("value", ""))[:24]))
            if len(got) >= a.limit:
                break
        cont = d.get("continue", {})
        if not cont:
            break

    rows = []
    for g in got:
        path = os.path.join(a.out, g["name"])
        try:
            req = urllib.request.Request(g["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                f.write(r.read())
            rows.append((g["name"], g["url"], g["license"], g["w"], g["h"], g["page"]))
            print("OK", g["name"], g["license"], g["w"], "x", g["h"])
        except Exception as e:
            print("FAIL", g["name"], e)

    with open(os.path.join(a.out, "sources.tsv"), "w") as f:
        f.write("file\tthumb_url\tlicense\tw\th\tpage\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print("SAVED", len(rows))


if __name__ == "__main__":
    main()
