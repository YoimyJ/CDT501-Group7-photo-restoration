# Human decisions 素材：4 个真实代理人员错误

> 报告 6.x 要求"至少三个真实代理人员错误：证据 / 纠正措施 / 验证"。以下四条均为实际发生，每条只摘 1–2 行关键证据。

## 案例 1｜编码代理装 gfpgan 时把 numpy 顶到 2.x，整条流水线起不来

- **证据**：按建议执行 `pip install gfpgan` 后，`import torch` 直接报 `RuntimeError: Numpy is not available`；`pip list` 显示 numpy 2.0.1。
- **纠正**：改为 `pip install gfpgan==1.3.8 --no-deps`，并回锁 `numpy==1.26.4`。
- **验证**：`import torch` 正常，`torch 2.1.0+cu121` 可用；25 张重跑后 per-image 指标与修复前一致（ΔE00 outside p95 仍为 1.379 均值）。若未察觉，会误判为"GPU 坏了"而放弃 GPU 路线。

## 案例 2｜facexlib 权重路径三处陷阱，同一个 81 MB 文件重复下载到超时

- **证据**：`detection_Resnet50_Final.pth` 放进 `facexlib/weights/` 后仍触发下载；日志出现 `Downloading ... detection_Resnet50_Final.pth` 两次，随后 Read timed out。
- **纠正**：把同一文件放到三处（`facexlib/weights/`、`gfpgan/weights/`、工作目录 `weights/`），并改用官方 release URL 预下载。
- **验证**：重跑日志中不再出现 `Downloading`，单张耗时从卡死回到 40 s 级（批跑 7.34–13.32 s/张）。该错误若未发现，会被误读成"模型加载慢"。

## 案例 3｜"声明区域"只取结构掩码，导致文字印章组被判 exit 3

- **证据**：审计首次跑文字印章组，`te_49526746388` 报 `structural_outside_declared_px=31842`，进程 exit 3——改动确实存在，但落在人脸框内、结构掩码外。
- **纠正**：把声明区域从"结构掩码"改为"结构掩码 ∪ 人脸框（外扩 25%）"。
- **验证**：25 张全部 `outside=0`、`auditor ok=True`；同时保留"人脸椭圆外零改动"这一更严的检查，避免口径放宽变成放水。
- **性质**：这是"测试通过但通过的理由不对"的反面——先失败、改口径、再用更严的子检查兜住。

## 案例 4｜编码代理建议"整图喂 GFPGAN"，会重绘非人脸区

- **证据**：早期 `face_smoke` 试验把整张图送进 GFPGAN，非人脸区域（背景、衣物）出现明显平滑与纹理改写，与"声明区域外零改动"直接冲突。
- **纠正**：改为关键点对齐 warp 到 512 → 仅 GFPGAN 修复 → 颜色匹配 → 椭圆 + 高斯羽化贴回（σ=max(3, 0.06×短边)）→ ArcFace 余弦 ≥0.60 才贴。
- **验证**：25 张中 16 张检出人脸、12 张实际贴回，最小余弦 0.639；结构掩码外改动仍为 0。
- **注**：同一轮里代理还建议"直接裁成正方形"，被否决改为比例补边（报告 4.2 Trade-off 2 已写入）。
