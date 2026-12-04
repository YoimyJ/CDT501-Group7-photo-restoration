# AGENTS.md

Instructions for an AI coding agent working in this repository. This file is part of
the CDT501 Group 7 submission ("Conservative Photo Restoration with a Change Map").
It records the operating contract under which the coding agent contributed code, so
that every change it makes can be attributed and audited.

Read this before touching any file. Where this file and the code disagree, the code
is wrong — report the conflict instead of silently "fixing" one side.

---

## 1. What this project is

A six-stage conservative restoration pipeline for scanned old photographs. Structural
repair is confined to a declared region; every modified pixel is recorded in a change
map and checked against a tolerance. No model is trained or fine-tuned:

* damage mask -> dual-threshold gate -> structural repair (optional face branch)
  -> constant global photometric layer -> per-pixel audit

The deliverable of any run is not "a prettier image" but "an image whose edits are
bounded and auditable".

## 2. Repository layout

```
AGENTS.md              this contract (agent-facing)
README.md              reproduction guide (human-facing)
check.py               self-check over the delivered audit records
code/pipeline/         the six stages + batch entry + dataset harvesting
code/scripts/          one-off environment setup (venv, deps, weights, smoke, ablation)
code/tools/            analysis and visualisation helpers (rank, panels, change map)
code/REPOS.txt         pinned commits of the two third-party repositories
输出/                    five acceptance samples, one folder per sample
输出/交接数据/           ledgers: env, weights, params, pollution log, errors, per-image CSV
```

Never restructure these directories. New files go into the directory that already owns
that responsibility.

## 3. Environment (must match; do not "upgrade")

```
Ubuntu 22.04 / Python 3.10.12 (venv) / RTX 3090 24 GB / driver 595.80
torch 2.1.0+cu121          torchvision 0.16.0+cu121
numpy 1.26.4               PINNED - see below
opencv-python 4.10.0.84    scikit-image 0.25.2
basicsr 1.4.2              facexlib 0.3.0        gfpgan 1.3.8
insightface 2.1            onnxruntime 1.23.2    onnx 1.16.2    dlib 20.0.1
```

Install the face-restoration package **without** its dependency resolution and keep
NumPy pinned, otherwise the stack breaks:

```bash
pip install gfpgan==1.3.8 --no-deps
pip install numpy==1.26.4
```

Reason: `gfpgan`'s loose dependency range pulls NumPy 2.x, and a torch build compiled
against the NumPy 1.x C ABI then fails at import with `RuntimeError: Numpy is not
available`. Do not work around this by upgrading torch.

## 4. Weights

Only officially released checkpoints. They are not committed here.

* `Bringing-Old-Photos-Back-to-Life` @ `33875ec` (detection + structural repair)
* `GFPGAN` @ `7552a77` (face restoration, `GFPGANv1.4.pth`)
* `insightface` `buffalo_l` (face detection + ArcFace identity embedding)

Three libraries look for the same file in three different directories
(`facexlib/weights/`, `gfpgan/weights/`, and a project-level `weights/`). Place one
copy in each; otherwise each library re-downloads the checkpoint and a slow link
turns this into a timeout.

Verification: hashes are recorded in `输出/交接数据/weights_sha256.txt`. If you change
or re-obtain a checkpoint, update that file in the same change.

## 5. Reproduce one image

```bash
python code/pipeline/run_six.py --in <input_dir> --out <output_dir> --face
```

Stages run in order: `prep_mask` -> `step2_mask` -> `step3_gate` -> `step4_repair`
-> `step4b_face` -> `step5_photometric` -> `step6_audit`.

Per-image artefacts land in `<output_dir>/<sample_id>/`: `01_pre.png` through
`07_final.png` plus `geom.json`, `mask_stats.json`, `gate.json`, `photometric.json`,
`report.json`, `diff.png`.

Then verify the delivered records:

```bash
python check.py
```

## 6. Hard constraints (non-negotiable)

1. **No training, no fine-tuning, no data augmentation.** Official checkpoints only.
2. **One forward pass per checkpoint per image.** Record the count; do not add passes
   to "improve" a result.
3. **No hand-drawn masks.** Masks must come from the detector plus the documented
   rules.
4. **Thresholds live in configuration and in `输出/交接数据/params.md`.** You may not
   invent, hard-code or retune a threshold. If a threshold looks wrong, raise it as an
   open question.
5. **Failure is loud.** A failed audit exits non-zero. Never degrade to a silent
   "return the unmodified image" path, never swallow an exception into a zero exit.
6. **Never tune parameters to hit a metric, and never drop a failing sample.**
7. **All numbers are produced by programs.** No estimates, no hand-typed values, no
   back-filling a result after the fact.
8. **Do not weaken the audit to make output pass.** If a legitimate region is missing
   from the declared set, add the region *and* keep the stricter sub-check.

## 7. Audit protocol (what "correct" means here)

Declared region = structural mask **union** face boxes expanded by 25%.

Per sample, all three must hold:

* `structural_outside_declared_px == 0` (no structural change outside the declared region)
* `audit.outside_changed_px == 0` (bitwise identity outside the hard mask, against the
  photometrically transformed reference)
* `audit.de00_outside_p95 <= 3.0` (CIEDE2000, measured after a 2 px Gaussian blur)

Reporting format: CIEDE2000 bands at 3.0 / 8.0; connected components >= 300 px are boxed
with coordinates for human review; any out-of-region pixel is marked magenta. A failing
sample sets exit code 3.

When you touch this logic, state in your reply which of the three assertions could
change and why.

## 8. How the coding agent must work

Every round ends with exactly four lines:

```
Files changed:  <paths, one line>
Commands run:   <verbatim, copy-pasteable>
Outputs:        <paths relative to repo root, with key numbers>
Open questions: <ids + one sentence each, or "none">
```

Rules:

* Do not set a value that belongs to the team. List it as an open question with your
  recommendation and its impact.
* Do not use evaluative words ("works well", "roughly", "about") in a receipt. Report
  numbers or report nothing.
* Declare every file you touched. Editing files outside your assigned scope without
  declaring it fails the round.
* Reviewable evidence goes into `输出/交接数据/`: `agent_errors.md`, `params.md`,
  `pollution_log.md`, `determinism.txt`. Keep them in sync with the code in the same
  change.

## 9. Source separation (must stay visible)

Three sources are never merged:

| Source | What it supplies | What it may not do |
|---|---|---|
| Pretrained models | candidate pixel changes | decide the repair region, or guarantee fidelity |
| Coding agent | scaffolding code, mask I/O, differencing, plotting, environment fixes | define thresholds, accept its own output, edit the audit criteria |
| Team | region definition, thresholds, accept/reject decisions, verification | - |

A model output or an agent suggestion is never a team conclusion. If you write a summary
line, label which of the three it came from.

## 10. Do not commit

Weights (`*.pth`, `*.onnx`), dataset pools, virtual environments, cache directories,
editor/OS metadata (`.DS_Store`, `Thumbs.db`, `__pycache__/`), credentials, SSH keys,
absolute personal paths. Paths inside helper scripts under `code/tools/` were hard-coded
to the build machine; keep that limitation documented rather than silently rewriting them.
