# Conservative Photo Restoration with a Change Map — project files

Repository: <https://github.com/YoimyJ/CDT501-Group7-photo-restoration> ·
Code under MIT (see `LICENSE`); sample images keep their source licences (Section 7).

Appendix for the CDT501 Group 7 report. This repository contains the code, the five
acceptance samples and the audit records behind the report's Section 5 (implementation),
Section 6 (evidence of effect) and Section 7 (human decisions).

**The claim under test** is narrow on purpose: structural repair is confined to a
declared region, and every modified pixel is recorded so a human reviewer can check it.
It is not a claim that all damage is removed, nor that restored detail is historically
accurate.

---

## 1. What a reviewer should be able to verify

1. The pipeline runs end to end on one image from the supplied code and official
   checkpoints, with no training.
2. Each of the five delivered samples carries an audit record whose three assertions
   hold: zero structural change outside the declared region, bitwise identity outside
   the hard mask, out-of-region CIEDE2000 p95 <= 3.0.
3. `check.py` re-verifies (2) from the records alone, without a GPU.

## 2. Layout

```
AGENTS.md                operating contract given to the coding agent
README.md                this file
check.py                 self-check over 输出/*/audit.json (stdlib only)
code/pipeline/           six stages + batch entry + dataset harvesting
code/scripts/            environment setup used on the build machine (bash)
code/tools/              analysis and visualisation helpers
code/REPOS.txt           pinned commits of the two third-party repositories
输出/<sample>/            five acceptance samples (see Section 4)
输出/二十五张评测/         side-by-side comparisons for the 25-image evaluation set
输出/交接数据/            ledgers: env, weights, params, pollution log, errors, per-image CSV
```

`code/README.md` is the original Chinese backup note for the server checkout; it lists
the same files and the version pins.

## 3. Quick start

Built and tested on Ubuntu 22.04, Python 3.10.12, RTX 3090 24 GB, driver 595.80.

```bash
# 1 environment (order matters; NumPy must stay at 1.26.4)
python3.10 -m venv venv && . venv/bin/activate
pip install torch==2.1.0+cu121 torchvision==0.16.0+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python==4.10.0.84 scikit-image basicsr==1.4.2 facexlib==0.3.0 insightface==2.1 dlib
pip install gfpgan==1.3.8 --no-deps
pip install numpy==1.26.4

# 2 third-party repositories (weights and code), pinned
git clone https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life    # 33875ec
git clone https://github.com/TencentARC/GFPGAN && cd GFPGAN && git checkout 7552a77

# 3 checkpoints: one copy in each of the three directories that libraries look into
#   facexlib/weights/, gfpgan/weights/, ./weights/
#   hashes are in 输出/交接数据/weights_sha256.txt

# 4 run one image
python code/pipeline/run_six.py --in <input_dir> --out <output_dir> --face

# 5 verify the delivered records (no GPU needed)
python check.py
```

Stage order: `prep_mask` -> `step2_mask` -> `step3_gate` -> `step4_repair`
-> `step4b_face` -> `step5_photometric` -> `step6_audit`.

Settings that must not drift are in `输出/交接数据/params.md`: gate thresholds
(coverage > 20%, hole area > 8%, hole side > 25%), face paste-back gate (ArcFace cosine
>= 0.60), photometric constants (WB +/-1%, gamma 1.02, contrast 1.03, sharpen 0.2),
audit thresholds (CIEDE2000 3.0 / 8.0, box >= 300 px).

## 4. Deliverables per sample

Five folders under `输出/`, one per acceptance sample:

| Folder | Content |
|---|---|
| `00_original.png` | input scan as received |
| `01_restored.png` | final image (black padding removed, original aspect kept) |
| `02_change_map.png` | every modified pixel, coloured by CIEDE2000 (saturated at 12) |
| `03_audit_mark.png` | banded marks (green <=3, orange 3-8, red >8) plus review boxes |
| `audit.json` | counts, percentiles, thresholds, coordinates of flagged regions |

| Sample | Declared px | Structural change | Share of canvas | In-region dE00 p95 | Out-of-region dE00 p95 | Flagged px | Boxes |
|---|---|---|---|---|---|---|---|
| 01_light_scratch_a | 77,089 | 60,453 | 45.08% | 6.80 | 2.891 | 17,766 | 9 |
| 02_light_scratch_d | 1,732 | 1,730 | 0.23% | 16.23 | 1.585 | 1,548 | 7 |
| 03_text_seal_te49832035837 | 16,494 | 16,487 | 2.71% | 25.49 | 2.168 | 15,774 | 6 |
| 04_crease_c036 | 176,312 | 121,315 | 18.11% | 12.53 | 1.577 | 82,659 | 28 |
| 05_crease_c050 | 454,997 | 181,127 | 22.82% | 8.01 | 2.531 | 56,223 | 24 |

All five: `structural_outside_declared_px = 0`, `audit.ok = true`. Sample 01 shows the
largest edit because the face branch repaints a whole aligned patch; the review boxes
mark exactly where a human should look.

Full evaluation (25 CC0 archival scans, five classes) is reported in the report's Section
6; the per-image and per-class figures are in `输出/交接数据/per_image.csv`,
`failure_top10.csv`, `ablation_noface.csv`, `timing.csv`.

The 25-image evaluation set is delivered as side-by-side comparisons in
`输出/二十五张评测/`, five images per damage class, folder names matching the `category`
column of `per_image.csv` (`light_scratch/`, `text_seal/`, `heavy_damage/`,
`noface_scene/`, `group/`). Every JPG is one pair: original on the left, the six-stage
output on the right, labelled `orig` and `MCR-A six-step`. `sheet_<class>.jpg` is the
five pairs of a class on one page, for quick review. 25 pairs plus 5 sheets, 7.4 MB in
total. The evaluation PNGs at full resolution (≈33 MB input plus ≈31 MB output) are not
shipped, to keep the package small; they are regenerated by `code/pipeline/run_six.py`
from the same public set, and their numbers are in `per_image.csv` (one row per image;
the 25 evaluation rows, plus 12 rows tagged `show2` from an early 12-image trial kept for
provenance).

## 5. Known limitations (carried, not hidden)

* Wide or soft creases the mask misses are left untouched (samples 04, 05 retain visible
  traces). Passing the audit means "nothing outside the region changed", not "the damage
  is gone".
* The face branch repaints a whole aligned 512 patch. Identity is checked by ArcFace
  cosine (>= 0.60, lowest accepted 0.639), but similarity does not certify that wrinkles
  or hair direction match history.
* Crack-over-text and seal regions remain an open gap; an OCR and seal-detection branch
  is the next step.
* Real archival scans have no clean reference, so PSNR/SSIM/LPIPS/FID are computed only
  on the synthetic subset (R1: 23.0393 / 0.7993 / 0.2778 / 54.0329). On real scans the
  evidence is the change map plus human review.

## 6. Reproducibility notes

* Determinism: two independent runs of the same image are **not** bitwise identical.
  Masks are identical (MD5 equal); the difference comes from cuDNN non-determinism in
  the deep repair stage (max 11/255, mean 0.03, 5.65% of pixels). Setting
  `torch.backends.cudnn.deterministic=True` and `benchmark=False` trades roughly 15%
  speed for bitwise repeatability. See `输出/交接数据/determinism.txt`.
* No training, no fine-tuning, one forward pass per checkpoint per image. The five
  samples and the 25-image evaluation set are disjoint from the selection pool
  (`pollution_log.md`); no hand-drawn masks were used anywhere.
* Helper scripts under `code/tools/` were iterated on the build machine and contain
  hard-coded `/root/oldphoto/...` paths. They are provenance, not a supported CLI.

## 7. Attribution

* Detection and structural repair: Wan et al. (2020), *Bringing Old Photos Back to Life*
  (CVPR), commit `33875ec`.
* Face restoration: Wang et al. (2021), GFPGAN, commit `7552a77`, weights `GFPGANv1.4`.
* Face detection and identity embedding: `insightface` `buffalo_l` (RetinaFace + ArcFace).
* Evaluation data: *Miscellany of Australian Historical Photography* (CC0, Hugging Face)
  for the 25-image set; `cyburn/qwen_edit_photo_restore` (unrestored side only) for
  three of the five acceptance samples.
* Gate design, region definition, thresholds, photometric layer, audit protocol and
  `check.py`: this project. Coding-agent contributions and the four corrected errors are
  documented in `输出/交接数据/agent_errors.md` and the report's Section 7.
