#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤②:模型掩码(主干 detection 模型) + 规则补充(大块污渍) + 门控
输入: <root>/<id>/01_pre.png  输出: 02_mask_hard.png / 03_mask_soft.png / 04_overlay.png / mask_stats.json
"""
import argparse, json, os, shutil, subprocess, sys
import cv2
import numpy as np

REPO = "/root/oldphoto/repo/Bringing-Old-Photos-Back-to-Life"
PY = "/root/oldphoto/venv/bin/python"
DET_THR = 0.4          # detection 输出阈值(脚本内部固定 0.4)
DILATE = 5
FEATHER = 3
TAU_COVER = 0.20
HOLE_AREA = 0.08
HOLE_SIDE = 0.25
BLOB_MIN_AREA = 0.003  # 规则补充只收面积>=0.3%的块
BLOB_MIN_THICK = 5     # 块的最小厚度,防止把细线/发丝收进来


def robust_thr(resp, k=5.0, floor=10.0, cap=45.0):
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)) * 1.4826)
    return float(min(cap, max(floor, med + k * max(mad, 1.0))))


def blob_mask(gray):
    """大核中值残差抓块状污渍;按面积与厚度过滤掉细线与边缘"""
    g = gray.astype(np.float32)
    resp = np.abs(g - cv2.medianBlur(gray, 45).astype(np.float32))
    thr = robust_thr(resp, k=6.0, floor=12.0, cap=60.0)
    m = (resp >= thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    total = float(m.shape[0] * m.shape[1])
    keep = np.zeros_like(m)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area / total < BLOB_MIN_AREA:
            continue
        if min(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) < BLOB_MIN_THICK:
            continue
        keep[lab == i] = 255
    return keep


def largest_blob(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return 0.0, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    total = float(mask.shape[0] * mask.shape[1])
    area_r = float(stats[idx, cv2.CC_STAT_AREA]) / total
    side_r = float(max(stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])) / float(mask.shape[0])
    return area_r, side_r


def run_detection(ids, pre_paths, tmp_in, tmp_out):
    if os.path.isdir(tmp_in):
        shutil.rmtree(tmp_in)
    os.makedirs(tmp_in)
    for pid, p in zip(ids, pre_paths):
        shutil.copy(p, os.path.join(tmp_in, pid + ".png"))
    cmd = [PY, "detection.py", "--GPU", "0", "--test_path", tmp_in,
           "--output_dir", tmp_out, "--input_size", "scale_256"]
    r = subprocess.run(cmd, cwd=os.path.join(REPO, "Global"),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:]); sys.exit("detection failed")
    return os.path.join(tmp_out, "mask")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="含 <id>/01_pre.png 的目录")
    ap.add_argument("--tmp", default="/root/oldphoto/work/_det_tmp")
    a = ap.parse_args()

    ids, pres = [], []
    for d in sorted(os.listdir(a.root)):
        p = os.path.join(a.root, d, "01_pre.png")
        if os.path.isfile(p):
            ids.append(d); pres.append(p)
    if not ids:
        sys.exit("no 01_pre.png under " + a.root)

    mdir = run_detection(ids, pres, os.path.join(a.tmp, "in"), os.path.join(a.tmp, "out"))

    rows = []
    for pid, pre in zip(ids, pres):
        img = cv2.imread(pre, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mm = cv2.imread(os.path.join(mdir, pid + ".png"), cv2.IMREAD_GRAYSCALE)
        if mm is None:
            print("WARN no model mask for", pid)
            mm = np.zeros(gray.shape, np.uint8)
        mm = cv2.resize(mm, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        bm = blob_mask(gray)
        union = cv2.bitwise_or(mm, bm)
        hard = cv2.dilate(union, np.ones((DILATE, DILATE), np.uint8))
        soft = cv2.GaussianBlur(hard, (0, 0), FEATHER)

        cov_m = float((mm > 0).mean())
        cov_b = float((bm > 0).mean())
        cov = float((hard > 0).mean())
        hole_a, hole_s = largest_blob(hard)
        tier = "rebuild" if (cov > TAU_COVER or hole_a > HOLE_AREA or hole_s > HOLE_SIDE) else "repair"

        out = os.path.join(a.root, pid)
        cv2.imwrite(os.path.join(out, "02a_mask_model.png"), mm)
        cv2.imwrite(os.path.join(out, "02b_mask_blob.png"), bm)
        cv2.imwrite(os.path.join(out, "02_mask_hard.png"), hard)
        cv2.imwrite(os.path.join(out, "03_mask_soft.png"), soft)
        ov = img.copy(); sel = hard > 0
        ov[sel] = (0.35 * np.array([0, 0, 255]) + 0.65 * ov[sel]).astype(np.uint8)
        cv2.imwrite(os.path.join(out, "04_overlay.png"), ov)

        st = dict(id=pid, cov_model=round(cov_m, 4), cov_blob=round(cov_b, 4),
                  coverage=round(cov, 4), largest_hole_area=round(hole_a, 4),
                  largest_hole_side=round(hole_s, 4), tier=tier)
        json.dump(st, open(os.path.join(out, "mask_stats.json"), "w"), ensure_ascii=False, indent=2)
        rows.append(st); print(json.dumps(st, ensure_ascii=False))
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
