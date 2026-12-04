#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤①+②:预处理与几何账本,规则掩码(缺陷/模糊)与门控
v2: 自适应阈值 + 分块模糊判定,避免整图过检
"""
import argparse, json, os, sys
import cv2
import numpy as np
from PIL import Image, ImageOps

NOISE_SIGMA = 3.0
TILE = 32
BLUR_VAR = 60.0
BLUR_CONTENT = 8.0
DILATE = 5
FEATHER = 3
BLUR_COVER = 0.35
TAU_COVER = 0.20
HOLE_AREA = 0.02
HOLE_SIDE = 0.05
MIN_COMP = 8


def imread_any(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.ascontiguousarray(np.array(im)[:, :, ::-1])


def step1_pre(img, max_side):
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_LANCZOS4)
    h2, w2 = img.shape[:2]
    side = max(h2, w2)
    pt, pl = (side - h2) // 2, (side - w2) // 2
    pb, pr = side - h2 - pt, side - w2 - pl
    work = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    geom = dict(orig_w=int(w), orig_h=int(h), scale=round(scale, 6), work_side=int(side),
                pad=[int(pl), int(pt), int(pr), int(pb)])
    return work, geom


def est_noise_sigma(gray):
    hp = gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)
    return float(np.median(np.abs(hp)) / 0.6745)


def robust_thr(resp, k=6.0, floor=12.0, cap=60.0):
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)) * 1.4826)
    return float(min(cap, max(floor, med + k * max(mad, 1.0))))


def defect_mask(gray):
    """中值滤波残差:中值保留物体边缘,抹掉宽度小于核的窄结构,残差大即划痕/霉点"""
    g = gray.astype(np.float32)
    resp = np.zeros_like(g)
    for k in (7, 15, 25):
        resp = np.maximum(resp, np.abs(g - cv2.medianBlur(gray, k).astype(np.float32)))
    thr = robust_thr(resp, k=5.0, floor=10.0, cap=45.0)
    m = (resp >= thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return remove_small(m, 6), thr


def blur_mask(gray):
    """分块:Laplacian 方差低 且有内容(局部标准差>阈值) -> 模糊块"""
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    h, w = gray.shape
    m = np.zeros((h, w), np.uint8)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            lt = lap[y:y + TILE, x:x + TILE]
            gt = gray[y:y + TILE, x:x + TILE].astype(np.float32)
            if lt.size < TILE * 4:
                continue
            if lt.var() < BLUR_VAR and gt.std() > BLUR_CONTENT:
                m[y:y + TILE, x:x + TILE] = 255
    m = cv2.medianBlur(m, 5)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return remove_small(m)


def remove_small(m, min_px=MIN_COMP):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            out[lab == i] = 255
    return out


def largest_blob(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return 0.0, 0.0, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    total = float(mask.shape[0] * mask.shape[1])
    area_r = float(stats[idx, cv2.CC_STAT_AREA]) / total
    side_r = float(max(stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])) / float(mask.shape[0])
    return area_r, side_r, int(n - 1)


def process_one(path, outdir, max_side):
    img = imread_any(path)
    work, geom = step1_pre(img, max_side)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    dm, dthr = defect_mask(gray)
    bm = blur_mask(gray)
    sigma = est_noise_sigma(gray)
    union = cv2.bitwise_or(dm, bm)
    hard = cv2.dilate(union, np.ones((DILATE, DILATE), np.uint8))
    soft = cv2.GaussianBlur(hard, (0, 0), FEATHER)

    cov_d = float((dm > 0).mean())
    cov_b = float((bm > 0).mean())
    hole_a, hole_s, ncomp = largest_blob(dm)
    structural_risk = (cov_d > TAU_COVER) or (hole_a > HOLE_AREA) or (hole_s > HOLE_SIDE)
    tier = "rebuild" if (structural_risk or cov_b > BLUR_COVER) else "repair"

    overlay = work.copy()
    sel = hard > 0
    overlay[sel] = (0.35 * np.array([0, 0, 255]) + 0.65 * overlay[sel]).astype(np.uint8)

    os.makedirs(outdir, exist_ok=True)
    for n, im in [("00_orig.png", img), ("01_pre.png", work), ("02_mask_hard.png", hard),
                  ("03_mask_soft.png", soft), ("04_overlay.png", overlay)]:
        cv2.imwrite(os.path.join(outdir, n), im)
    stats = dict(id=os.path.basename(outdir), defect_thr=round(dthr, 2),
                 noise_sigma=round(sigma, 3), noise_flag=bool(sigma > NOISE_SIGMA),
                 cov_defect=round(cov_d, 4), cov_blur=round(cov_b, 4),
                 largest_hole_area=round(hole_a, 4),
                 largest_hole_side=round(hole_s, 4), n_components=int(ncomp), tier=tier)
    json.dump(geom, open(os.path.join(outdir, "geom.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(stats, open(os.path.join(outdir, "mask_stats.json"), "w"), ensure_ascii=False, indent=2)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--out", dest="outdir", required=True)
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
    files = sorted(f for f in os.listdir(a.indir) if f.lower().endswith(exts))
    if not files:
        print("no image in", a.indir); sys.exit(1)
    for f in files:
        pid = os.path.splitext(f)[0]
        print(json.dumps(process_one(os.path.join(a.indir, f), os.path.join(a.outdir, pid), a.max_side),
                         ensure_ascii=False))
    print("TOTAL", len(files))


if __name__ == "__main__":
    main()
