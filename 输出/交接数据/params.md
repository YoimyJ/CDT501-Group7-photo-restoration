# 参数口径一页（复现报告 4.3 / 5 节所需的全部数值）

## 输入与几何
- 输入：PNG/JPEG，长边 256–2048；工作分辨率长边 **1024**
- 补边：比例补边（不裁边），`pad=[l,t,r,b]` 写入 `geom.json`；`07_final` 按 pad 裁回原比例

## 掩码
- 硬掩码：划痕/折痕/斑点像素级阈值 + 模型掩码 `02a_mask_model.png` + 连通域 `02b_mask_blob.png`
- 结构掩码 = 硬掩码 ∪ 细化脊（13×13 开运算 → 膨胀 5 像素 → 与硬掩码求交）
- 人脸框：insightface buffalo_l，`det_thresh=0.35`，facexlib 兜底；外扩 **25%**

## 门控与修复
- 双阈值门控 τ = **0.20**（掩码覆盖率低于 τ 走"点状修复"，高于 τ 走"重建"）
- 多尺度中值 k = 5 / 9 / 15；NS（Navier-Stokes）inpaint 填充
- 人脸：关键点 warp 到 **512**，GFPGAN weight **0.8**，颜色匹配后椭圆 + 高斯羽化贴回，σ = max(3, 0.06×短边)
- 贴回门槛：ArcFace 余弦 ≥ **0.60**

## 全局光度层（常量参数，全图一致）
- 白平衡 ±**1%**、gamma **1.02**、对比 **1.03**、锐化 **0.2**
- 审计参照物：同一变换作用于预处理图 → `06_ref_photometric_pre.png`

## 审计阈值
- 变更图：ΔE00 分档 **3.0 / 8.0**（绿 ≤3 / 橙 3–8 / 红 >8）；越界像素标洋红（实测 0）
- 硬约束：声明区域（结构掩码 ∪ 人脸框）外结构改动必须 **0 像素**；区域外 ΔE00 p95 ≤ **3.0**
- 连通块 ≥ **300 px** 才画框，坐标写入 `audit.json.flagged_regions`
- 失败即有：审计不通过 → 进程 **exit 3**，不出图

## 环境
Ubuntu 22.04 / CUDA 12.1 / Python 3.10.12 / torch 2.1.0+cu121 / torchvision 0.16.0 /
numpy 1.26.4（必须锁死）/ opencv 4.10.0.84 / basicsr 1.4.2 / facexlib 0.3.0 / dlib 20.0.1 /
gfpgan 1.3.8（--no-deps）/ insightface 2.1 / onnxruntime 1.23.2 / onnx 1.16.2 + ml_dtypes 0.4.1
RTX 3090 24GB（驱动 595.80）/ 16 核 / 62 GB
