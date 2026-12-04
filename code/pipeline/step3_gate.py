#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤③:门控。读 mask_stats.json,写 gate.json,决定 repair / rebuild 与改动预算"""
import argparse, json, os

TAU_COVER = 0.20
HOLE_AREA = 0.08
HOLE_SIDE = 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    rows = []
    for pid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, pid)
        sp = os.path.join(d, "mask_stats.json")
        if not os.path.isfile(sp):
            continue
        st = json.load(open(sp))
        cov = st.get("coverage", 0.0)
        ha = st.get("largest_hole_area", 0.0)
        hs = st.get("largest_hole_side", 0.0)
        reasons = []
        if cov > TAU_COVER:
            reasons.append("覆盖率 %.2f%% > %.0f%%" % (cov * 100, TAU_COVER * 100))
        if ha > HOLE_AREA:
            reasons.append("最大孔面积 %.2f%% > %.0f%%" % (ha * 100, HOLE_AREA * 100))
        if hs > HOLE_SIDE:
            reasons.append("最大孔边长 %.2f%% > %.0f%%" % (hs * 100, HOLE_SIDE * 100))
        tier = "rebuild" if reasons else "repair"
        gate = dict(id=pid, tier=tier, reasons=reasons or ["结构改动在预算内"],
                    coverage=round(cov, 4),
                    change_budget_px=int(round(cov * 1024 * 1024)),
                    face_policy="mask_and_box" if tier == "repair" else "off_by_default")
        json.dump(gate, open(os.path.join(d, "gate.json"), "w"), ensure_ascii=False, indent=2)
        rows.append(gate)
        print(json.dumps(gate, ensure_ascii=False))
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
