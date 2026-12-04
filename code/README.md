# 老照片修复 · 服务器项目代码备份

备份自构建服务器（主机地址已脱敏）的 `/root/oldphoto`，**只含自写代码，不含权重、候选池、产物、虚拟环境**。取回时间 2026-11-28。

```
code/
├─ pipeline/     六步主干（步骤①②④④b⑤⑥ + 批处理入口 + 素材抓取）
├─ scripts/      服务器一次性环境脚本（建 venv、装依赖、下权重、冒烟、消融）
├─ tools/        分析/出图用的临时脚本（排序、拼图、三联图、变更图与审核图生成）
├─ REPOS.txt     两个第三方仓库的 commit
└─ README.md
```

## pipeline/ —— 主干，按步骤顺序

| 文件 | 步骤 | 干什么 |
|---|---|---|
| `run_six.py` | 总入口 | 依次调下面各步；`--face` 打开 ④b 人脸分支 |
| `prep_mask.py` | ①+② | 缩放补边、去噪、缺陷概率图、硬/软掩码、`geom.json`/`mask_stats.json` |
| `step2_mask.py` | ② | 用模型检测出掩码（`detection.py` 跑完后二值化） |
| `step3_gate.py` | ③ | 门控：覆盖率>20%、孔面积>8%、孔边长>25% → rebuild，否则 repair；写 `gate.json` |
| `step4_repair.py` | ④ | 细脊提取 + 多尺度中值 + 邻域修补，避开人脸框 |
| `step4b_face.py` | ④b | insightface 检框 → 512 对齐 → GFPGAN 只修这块 → 颜色匹配 → 椭圆羽化贴回 → ArcFace 余弦 ≥0.6 才贴 |
| `step5_photometric.py` | ⑤ | 全局常量光度（WB/gamma/contrast/sharpen），只从预处理图估参 |
| `step6_audit.py` | ⑥ | 三条断言 + ΔE00 p95，写 `report.json`、`diff.png`、`07_final.png`（裁黑边） |
| `run_final.sh` / `run_eval_face.sh` | — | 五类评测集批量跑 |
| `fetch_hf.py` / `fetch_commons.py` / `harvest_pool.py` / `harvest_more.py` / `analyze_pool.py` | — | 素材抓取与筛选 |

## scripts/

`setup_base.sh` → `setup_torch.sh` → `setup_deps.sh/2/3` 是按顺序踩坑装起来的（numpy 必须锁 1.26.4）；`dl_weights.sh` 下权重；`smoke.sh` 冒烟；`abl.sh` 消融。

## tools/

这些是在 `/tmp` 里迭代出来的分析脚本，路径写死为 `/root/oldphoto/...`，在服务器上直接跑：

- `rank4.py` — 候选池筛折痕/模糊（顶帽 + 拉普拉斯方差 + 掩码统计）
- `tri2.py` — 原图 / 掩码 / 修复 三联图
- `mkdeliver2.py` / `redraw2.py` — 变更图 + 审核标记图 + `audit.json`（**交付版就是 redraw2 出的**）
- `ov.py`、`pairsh2.py`、`sheet_cy.py`、`grab_cyburn.py` 等 — 联系表、对照图、数据集抓取

> 提交前已清掉迭代中被取代的中间版本（`rank`/`rank2`/`rank3`、`tri`、`pairsh`、`redraw`、`mkdeliver`、`mk2`、`mkcmp`、`mkshow`、`mkface`、`mkpairs`），避免助教看到多份近似脚本而误判主代码。

## 第三方仓库（未备份，体积 3.5G，重下即可）

- `Bringing-Old-Photos-Back-to-Life` @ `33875ec`
- `GFPGAN` @ `7552a77`

## 环境（照这个版本装才不崩）

```
Python 3.10.12 / RTX 3090 / 驱动 595.80
torch 2.1.0+cu121        torchvision 0.16.0+cu121
numpy 1.26.4             ← 必须锁死，装 gfpgan 时必须 --no-deps
opencv-python 4.10.0.84  scikit-image 0.25.2  scipy 1.15.3  Pillow 12.3.0
basicsr 1.4.2  facexlib 0.3.0  gfpgan 1.3.8  insightface 2.1
onnx 1.16.2  onnxruntime 1.23.2  dlib 20.0.1
```

## 跑一张

```bash
cd /root/oldphoto
venv/bin/python pipeline/run_six.py --in raw/show1 --out out/show1 --face
```

产物全在 `out/<批次>/<id>/`：从 `01_pre.png` 到 `07_final.png`，加四个 json 账本。
