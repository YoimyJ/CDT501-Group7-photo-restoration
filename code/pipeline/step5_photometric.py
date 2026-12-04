#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤⑤:光度层。全图施加同一组常量变换(白平衡增益 / gamma / 对比 / unsharp),
不使用任何空间可变或局部自适应算子 —— 否则等于在掩码外偷偷改结构。
同时把"同一变换作用在预处理图上"的结果存为 06_ref_photometric_pre.png,
供步骤⑥逐比特核对:掩码外必须与这份参照完全一致。
"""
import argparse, json, os
import cv2
import numpy as np

WB_CLAMP = 0.01
GAMMA = 1.02
CONTRAST = 1.03
SHARPEN = 0.2
SHARP_SIGMA = 1.0


def transform(img, gains, pivot):
    f = img.astype(np.float32)
    for c in range(3):
        f[:, :, c] *= gains[c]
    f = np.clip(f, 0, 255) / 255.0
    f = np.power(f, 1.0 / GAMMA)
    f = np.clip((f - pivot) * CONTRAST + pivot, 0, 1) * 255.0
    out = np.clip(f, 0, 255).astype(np.uint8)
    if SHARPEN > 0:
        blur = cv2.GaussianBlur(out, (0, 0), SHARP_SIGMA)
        out = cv2.addWeighted(out, 1 + SHARPEN, blur, -SHARPEN, 0)
    return out


def gray_world(img, clamp=WB_CLAMP):
    m = img.reshape(-1, 3).mean(axis=0)
    g = float(m.mean())
    return np.clip(g / np.maximum(m, 1e-6), 1 - clamp, 1 + clamp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()

    rows = []
    for pid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, pid)
        src = os.path.join(d, "05b_face.png")
        if not os.path.isfile(src):
            src = os.path.join(d, "05_struct.png")
        pre_p = os.path.join(d, "01_pre.png")
        if not (os.path.isfile(src) and os.path.isfile(pre_p)):
            continue
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        pre = cv2.imread(pre_p, cv2.IMREAD_COLOR)
        gains = gray_world(pre)          # 参数只从参照图估计,保证两次施加完全同参
        pivot = pre.mean() / 255.0

        out = transform(img, gains, pivot)
        ref = transform(pre, gains, pivot)          # 审计参照:同一变换作用在预处理图上
        struct = cv2.imread(os.path.join(d, "05a_mask_struct.png"), cv2.IMREAD_GRAYSCALE)
        out[struct == 0] = ref[struct == 0]          # 边界回写:改动集恰好等于声明区域
        cv2.imwrite(os.path.join(d, "06_photometric.png"), out)
        cv2.imwrite(os.path.join(d, "06_ref_photometric_pre.png"), ref)

        st = dict(id=pid, wb_gain=[round(float(x), 4) for x in gains],
                  gamma=GAMMA, contrast=CONTRAST, sharpen=SHARPEN, sharpen_sigma=SHARP_SIGMA,
                  absdiff_max=int(np.abs(out.astype(np.int16) - img.astype(np.int16)).max()),
                  note="global-constant transform; reference = same transform on pre")
        json.dump(st, open(os.path.join(d, "photometric.json"), "w"), ensure_ascii=False, indent=2)
        rows.append(st); print(json.dumps(st, ensure_ascii=False))
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
