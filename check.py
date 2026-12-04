#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check.py - acceptance check for the five delivered samples.

Re-verifies, from the delivered audit records only (no GPU, no model weights), the
claim made in the report: repair is confined to the declared region, and outside that
region nothing structural changed.

For every sample folder under <root>/<sample>/ it asserts:
  A1  the four artefacts are readable PNGs and audit.json parses
  A2  audit.json says ok == true
  A3  structural_outside_declared_px == 0   (no structural change outside declared region)
  A4  audit.outside_changed_px == 0         (bitwise identity outside the hard mask)
  A5  audit.de00_outside_p95 <= threshold   (CIEDE2000 p95 outside, default 3.0)

Note on sizes: 02/03 carry a caption strip above the image and may be resampled to
760 px wide, so they are deliberately not required to match 01 pixel-for-pixel in size;
their dimensions are printed for transparency.

Exit code 0 if everything passes, 3 otherwise - the same code the pipeline's stage 6
uses, so a failing record cannot be mistaken for a pass.

Usage:
    python check.py                 # checks <script dir>/输出
    python check.py --root <dir>    # checks another directory of sample folders
"""

import argparse
import json
import os
import struct
import sys

PNGS = ["00_original.png", "01_restored.png", "02_change_map.png", "03_audit_mark.png"]
REQUIRED = PNGS + ["audit.json"]
DEFAULT_DE_THRESHOLD = 3.0


def png_size(path):
    """Return (width, height) by reading the IHDR chunk; None if not a PNG."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return w, h
    except OSError:
        return None


def check_sample(folder):
    """Return (ok, rows, reasons, note) for one sample folder."""
    rows, reasons = [], []
    sizes = {}

    for name in REQUIRED:
        if not os.path.isfile(os.path.join(folder, name)):
            reasons.append("missing %s" % name)
    if reasons:
        return False, rows, reasons, ""

    for name in PNGS:
        sizes[name] = png_size(os.path.join(folder, name))
        if sizes[name] is None:
            reasons.append("%s is not a readable PNG" % name)

    try:
        with open(os.path.join(folder, "audit.json"), "r", encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError) as exc:
        return False, rows, ["audit.json unreadable: %s" % exc], ""

    audit = rec.get("audit") or {}
    thr = (audit.get("thresholds") or {}).get("de00_outside_p95_max", DEFAULT_DE_THRESHOLD)

    rows = [
        ("A2 audit.ok", audit.get("ok"), True, bool(audit.get("ok"))),
        ("A3 out-of-region structural px", rec.get("structural_outside_declared_px"), 0,
         rec.get("structural_outside_declared_px") == 0),
        ("A4 out-of-region changed px", audit.get("outside_changed_px"), 0,
         audit.get("outside_changed_px") == 0),
        ("A5 out-of-region dE00 p95", audit.get("de00_outside_p95"), float(thr),
         audit.get("de00_outside_p95") is not None
         and audit.get("de00_outside_p95") <= thr),
    ]

    for label, value, limit, passed in rows:
        if not passed:
            reasons.append("%s: %r (limit %r)" % (label, value, limit))

    note = "restored=%s declared=%s in-region_p95=%s flagged_px=%s boxes=%s" % (
        sizes.get("01_restored.png"), rec.get("declared"),
        rec.get("structural_dE00_p95"), rec.get("pixels_over_threshold"),
        rec.get("flagged_region_count"))
    return (not reasons), rows, reasons, note


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(here, "输出"))
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print("FAIL: no such directory: %s" % args.root)
        return 3

    samples = [d for d in sorted(os.listdir(args.root))
               if os.path.isdir(os.path.join(args.root, d))
               and os.path.isfile(os.path.join(args.root, d, "audit.json"))]
    if not samples:
        print("FAIL: no sample folder with audit.json under %s" % args.root)
        return 3

    failed = 0
    print("%-32s %-5s %s" % ("sample", "res", "detail"))
    print("-" * 104)
    for sid in samples:
        ok, rows, reasons, note = check_sample(os.path.join(args.root, sid))
        print("%-32s %-5s %s" % (sid, "PASS" if ok else "FAIL", note))
        for label, value, limit, passed in rows:
            print("    %-32s %-14r limit %-8r %s"
                  % (label, value, limit, "ok" if passed else "VIOLATION"))
        for r in reasons:
            print("    !! %s" % r)
        failed += 0 if ok else 1

    print("-" * 104)
    print("samples=%d passed=%d failed=%d" % (len(samples), len(samples) - failed, failed))
    return 0 if failed == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
