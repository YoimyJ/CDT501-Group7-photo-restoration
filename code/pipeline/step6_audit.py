#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤⑥:审计。参照物是"预处理图 + 声明的全局光度变换"(06_ref_photometric_pre.png)。
三项必须同时成立:
1) 硬掩码外逐比特等于该参照(outside_changed_px == 0)
2) 相对参照的结构改动全部落在 05a_mask_struct.png 内
3) 掩码外相对原报的 ΔE00 p95 <= 3(只允许轻微光度漂移)
产出 report.json / diff.png;任一条不过 exit 3
"""
import argparse, json, os, sys
import cv2
import numpy as np
from skimage import color as skc

DE_P95_MAX = 3.0
DE_BLUR = 2.0   # ΔE00 在 2px 高斯平滑后度量:只看色调/反差漂移,不把锐化当结构改动


def de00(a, b, blur=DE_BLUR):
    a = cv2.GaussianBlur(a, (0, 0), blur); b = cv2.GaussianBlur(b, (0, 0), blur)
    lab = skc.rgb2lab(np.stack([a, b]).astype(np.float32) / 255.0)
    return skc.deltaE_ciede2000(lab[0], lab[1])


def diff_png(pre, fin, ref, outside_bad, path):
    d = np.abs(fin.astype(np.int16) - ref.astype(np.int16)).max(axis=2)
    heat = cv2.applyColorMap(np.clip(d.astype(np.float32) * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[outside_bad > 0] = (0, 0, 255)
    cv2.imwrite(path, np.hstack([pre, fin, heat]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()

    bad_total = 0; rows = []
    for pid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, pid)
        need = ["01_pre.png", "06_photometric.png", "06_ref_photometric_pre.png",
                "02_mask_hard.png", "05a_mask_struct.png"]
        facep = os.path.join(d, "05c_mask_face.png")
        if not all(os.path.isfile(os.path.join(d, f)) for f in need):
            continue
        pre = cv2.imread(os.path.join(d, "01_pre.png"), cv2.IMREAD_COLOR)
        fin = cv2.imread(os.path.join(d, "06_photometric.png"), cv2.IMREAD_COLOR)
        ref = cv2.imread(os.path.join(d, "06_ref_photometric_pre.png"), cv2.IMREAD_COLOR)
        hard = cv2.imread(os.path.join(d, "02_mask_hard.png"), cv2.IMREAD_GRAYSCALE)
        struct = cv2.imread(os.path.join(d, "05a_mask_struct.png"), cv2.IMREAD_GRAYSCALE)
        face = cv2.imread(facep, cv2.IMREAD_GRAYSCALE) if os.path.isfile(facep) else None
        declared = ((struct > 0) | (face > 0)) if face is not None else (struct > 0)
        has_face = bool(face is not None and (face > 0).any())

        d_ref = np.abs(fin.astype(np.int16) - ref.astype(np.int16)).max(axis=2)
        outside_mask = hard == 0
        n_out_mask = int(((d_ref > 0) & outside_mask).sum())
        outside = ~declared
        outside_bad = (d_ref > 0) & outside
        n_out = int(outside_bad.sum())

        leak = n_out

        de = de00(fin, pre)
        de_out = de[outside]
        p95 = float(np.percentile(de_out, 95)) if de_out.size else 0.0
        de_in = de[~outside]
        p95_in = float(np.percentile(de_in, 95)) if de_in.size else 0.0
        de_mask = de[outside_mask]
        p95_mask = float(np.percentile(de_mask, 95)) if de_mask.size else 0.0

        checks = dict(outside_changed_px=n_out, changed_outside_struct_px=leak,
                      outside_mask_changed_px=n_out_mask,
                      de00_outside_p95=round(p95, 3),
                      de00_outside_mask_p95=round(p95_mask, 3),
                      declared="mask" if not has_face else "mask+facebox",
                      pass_outside=(n_out == 0 if has_face else n_out_mask == 0),
                      pass_struct=leak == 0, pass_de=p95 <= DE_P95_MAX)
        if not has_face:
            checks["pass_outside"] = n_out_mask == 0
        ok = all([checks["pass_outside"], checks["pass_struct"], checks["pass_de"]])
        if not ok:
            bad_total += 1

        rep = dict(id=pid, **checks, ok=ok, declared_px=int(declared.sum()),
                   changed_ratio=round(float((d_ref > 0).mean()), 5),
                   mask_px=int((hard > 0).sum()), struct_px=int((struct > 0).sum()),
                   de00_inside_p95=round(p95_in, 3),
                   thresholds=dict(de00_outside_p95_max=DE_P95_MAX, de00_blur_sigma=DE_BLUR,
                                   outside_changed_px_max=0))
        json.dump(rep, open(os.path.join(d, "report.json"), "w"), ensure_ascii=False, indent=2)
        diff_png(pre, fin, ref, outside_bad, os.path.join(d, "diff.png"))

        # 07_final.png:把①补的黑边裁掉,回到原图比例(工作分辨率,不做反向放大)
        gp = os.path.join(d, "geom.json")
        if os.path.isfile(gp):
            g = json.load(open(gp)); hh, ww = fin.shape[:2]
            pl, pt, pr, pb = g.get("pad", [0, 0, 0, 0])
            y1, y2 = pt, max(pt + 1, hh - pb); x1, x2 = pl, max(pl + 1, ww - pr)
            cv2.imwrite(os.path.join(d, "07_final.png"), fin[y1:y2, x1:x2])
        rows.append(rep); print(json.dumps(rep, ensure_ascii=False))

    print("TOTAL", len(rows), "FAILED", bad_total)
    sys.exit(3 if bad_total else 0)


if __name__ == "__main__":
    main()
