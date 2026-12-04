# 素材池与污染记录

记录时间：2026-11-28（服务器时区 UTC）。所有图片**仅用于选片与测试，未参与任何训练或微调**（全部采用公开发布的预训练权重）。

| 目录 | 张数 | 来源 | 用途 | 是否进论文/交接数据 |
|---|---|---|---|---|
| `raw/eval/{text_seal,group,noface_scene,heavy_damage,light_scratch}` | 25（每类 5） | HuggingFace `Miscellany_of_Australian_Historical_Photography`（CC0） | 主评测集，六步全流程 + 人脸分支 | ✅ 进 `per_image.csv` 前 25 行、`out/final` |
| `raw/pool` | 60 | 同上数据集，早期抓取 | 第一轮选片（按掩码覆盖率/最长连通域/拉普拉斯方差筛），未用于评测 | ❌ 仅选片，已废弃 |
| `raw/pool2` | 200 | 同上数据集，offset 递增补抓 | 第二轮选片（顶帽+方差），全部跑过 ①② 预处理的掩码 | ❌ 仅选片 |
| `raw/cyburn` | 96 | HuggingFace `cyburn/qwen_edit_photo_restore_v1.0-dataset` 的 control 侧 | 第三轮选片，真实家庭老照片（折痕/褪色/划痕多） | 部分：其中 12 张进 show2 |
| `raw/show1` | 11 | 从 pool2 挑 | 展览级样张筛选（第一版候选） | ❌ 未采用（效果多为重绘背景） |
| `raw/show2` | 12 | 从 cyburn 挑 | 最终样张池；其中 6 张进三联画、5 张进 `输出/` | ✅ 5 张进交付（c_036、c_050 等） |
| `raw/det` | 1（c_050 副本） | show2 | 双跑一致性测试 | ✅ 结论进 `determinism.txt` |
| `raw/web`、`raw/cmp`、`raw/one`、`raw/smoke`、`raw/face_smoke` | 6 / 1 / 1 / 1 / 3 | 早期试抓与冒烟 | 环境验证、人脸分支冒烟 | ❌ 不进任何表 |

## 需要向对方说明的三点

1. **评测集与选片池不重叠**：`raw/eval` 25 张只在评测流程里出现，从没进过选片池；pool/pool2/cyburn 的图没有一张进 `out/final`。
2. **`raw/eval` 有一张坏图**：`Miscellany__flickr_49986946947`（`cv2.imread` 返回 None），已在 harvest 阶段跳过，不在 25 张里，也不在任何指标里。
3. **调参痕迹**：④ 阶段试过 `--Quality_restore`、Scratch 整片掩码、纯 inpaint 三种，只在单张（`he_5960028146` 等）上试，没有据此改动任何阈值；最终阈值 τ=0.20、ΔE≤3.0 是评测前定死、25 张全程未变的。
