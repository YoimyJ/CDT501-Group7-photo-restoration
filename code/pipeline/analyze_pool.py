#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给候选池打标签:缺陷覆盖率 + 人脸数 + 联系表(montage),供人工挑选五类素材"""
import json, os, sys
import cv2
import dlib
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "work/pool"
OUT_TSV = os.path.join(ROOT, "pool_metrics.tsv")
MONT = os.path.join(ROOT, "montage.jpg")
TILE = 180
COLS = 8


def faces_in(path):
    img = cv2.imread(path)
    if img is None:
        return -1
    h, w = img.shape[:2]
    s = 900.0 / max(h, w)
    small = cv2.cvtColor(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
    det = dlib.get_frontal_face_detector()
    try:
        return len(det(small, 0))
    except Exception:
        return 0


def main():
    ids = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
    rows, tiles = [], []
    for pid in ids:
        d = os.path.join(ROOT, pid)
        st = json.load(open(os.path.join(d, "mask_stats.json"))) if os.path.isfile(os.path.join(d, "mask_stats.json")) else {}
        nf = faces_in(os.path.join(d, "01_pre.png"))
        rows.append(dict(id=pid, faces=nf, cov_model=st.get("cov_model", 0), cov_blob=st.get("cov_blob", 0),
                         coverage=st.get("coverage", 0), tier=st.get("tier", "")))
        pre = cv2.imread(os.path.join(d, "01_pre.png"))
        if pre is not None:
            tiles.append((pid, cv2.resize(pre, (TILE, TILE), interpolation=cv2.INTER_AREA)))

    with open(OUT_TSV, "w") as f:
        f.write("idx\tid\tfaces\tcov_model\tcov_blob\tcoverage\ttier\n")
        for i, r in enumerate(rows):
            f.write("%d\t%s\t%d\t%.4f\t%.4f\t%.4f\t%s\n" % (i, r["id"], r["faces"], r["cov_model"],
                                                           r["cov_blob"], r["coverage"], r["tier"]))

    n = len(tiles); nrows = (n + COLS - 1) // COLS
    canvas = np.full((nrows * TILE, COLS * TILE, 3), 255, np.uint8)
    for i, (pid, t) in enumerate(tiles):
        r, c = divmod(i, COLS)
        canvas[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
        cv2.putText(canvas, str(i), (c * TILE + 5, r * TILE + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(MONT, canvas)
    print("rows", n, "->", OUT_TSV, MONT)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
