# SpheraQA

[English](README.md)

SpheraQA 是统一采用 **3 层 × 18 项细粒度子任务** 体系的英文空间音频理解评测基准，共包含 **14,600 道题目**，全部使用本地 Python 确定性程序评分（不依赖任何外部大模型 API）。数据集由三个子集组成：

| 子集 | 题目数量 | 音频数量 | 音频格式与分发方式 |
| --- | ---: | ---: | --- |
| `SpheraQA-Core` | 9,000 | 4,323 | 16 kHz 四通道 FOA（`ACN/SN3D`），经 SHA-256 校验后以压缩分卷托管于 ModelScope |
| `SpheraQA-RealWorld-A` | 3,200 | 844 | 16 kHz 四通道 FOA（`ACN/SN3D`），Zoom H3-VR 实录，托管于 ModelScope |
| `SpheraQA-RealWorld-B` | 2,400 | 885 | 16 kHz 四通道 FOA（`ACN/SN3D`），提供 YouTube 视频 ID、起始时间戳、英文三人共识标注与一键抽取脚本 |
| **合计** | **14,600** | **6,052** | 全部子集统一坐标系与确定性评分器 |

## 3 层 × 18 项标准子任务

| 层级 | 标准 `task` 名称 | Core | RealWorld-A | RealWorld-B | 合计 |
| --- | --- | ---: | ---: | ---: | ---: |
| L1 空间感知 | `l1_continuous_doa_distance` | 500 | 380 | 400 | 1,280 |
| L1 空间感知 | `l1_polar_coords_and_trajectory` | 500 | 0 | 0 | 500 |
| L1 空间感知 | `l1_directional_hemifield` | 500 | 280 | 400 | 1,180 |
| L1 空间感知 | `l1_source_count_and_acoustics` | 500 | 140 | 0 | 640 |
| L1 空间感知 | `l1_motion_state` | 500 | 200 | 400 | 1,100 |
| L1 空间感知 | `l1_motion_direction_3d` | 500 | 200 | 0 | 700 |
| L2 多声源关系 | `l2_location_given_identity` | 500 | 400 | 400 | 1,300 |
| L2 多声源关系 | `l2_identity_given_location` | 500 | 0 | 0 | 500 |
| L2 多声源关系 | `l2_target_speech_transcription` | 500 | 0 | 0 | 500 |
| L2 多声源关系 | `l2_pairwise_distance_and_elevation` | 500 | 400 | 400 | 1,300 |
| L2 多声源关系 | `l2_relative_direction_and_navigation` | 500 | 0 | 0 | 500 |
| L2 多声源关系 | `l2_spatiotemporal_order_and_interval` | 500 | 400 | 0 | 900 |
| L3 高阶空间推理 | `l3_controlled_yaw_and_bearing` | 500 | 0 | 0 | 500 |
| L3 高阶空间推理 | `l3_causal_height_and_equal_w` | 500 | 0 | 0 | 500 |
| L3 高阶空间推理 | `l3_counterfactual_listener_rotation` | 500 | 400 | 400 | 1,300 |
| L3 高阶空间推理 | `l3_counterfactual_source_intervention` | 500 | 0 | 0 | 500 |
| L3 高阶空间推理 | `l3_multihop_spatiotemporal_reasoning` | 500 | 200 | 0 | 700 |
| L3 高阶空间推理 | `l3_physical_consistency_and_abduction` | 500 | 200 | 0 | 700 |
| **合计** | **18 项标准子任务** | **9,000** | **3,200** | **2,400** | **14,600** |

详细字段说明、评分容差与 RealWorld-B 抽取流程见 [DATASET.md](DATASET.md)。

## 下载与准备音频

数据压缩包与题库托管于 [ModelScope](https://modelscope.cn/datasets/Konoyo/SpheraQA)。

```bash
python3 -m pip install "modelscope>=1.40.3" numpy scipy soundfile
modelscope download Konoyo/SpheraQA --repo-type dataset --local-dir . \
  --include spheraqa.jsonl media.jsonl audio_parts.json \
  realworld_b_youtube_manifest.jsonl realworld_b_consensus_annotations.jsonl "audio/parts/*"
python3 prepare_audio.py
```

校验已解压音频完整性：

```bash
python3 prepare_audio.py --verify-only
```

### RealWorld-B（YouTube 360° FOA 合规获取）

本仓库与 ModelScope 不直接分发第三方 YouTube 原始音轨。请使用 `prepare_realworld_b.py`（依赖 `yt-dlp` 与 `ffmpeg`）依据 `realworld_b_youtube_manifest.jsonl` 从原视频链接下载四通道 Ambisonics 音轨、按精确起始秒数切片并重采样至 16 kHz 四通道 `ACN/SN3D` WAV：

```bash
python3 -m pip install yt-dlp
python3 prepare_realworld_b.py --manifest realworld_b_youtube_manifest.jsonl --output-dir . --workers 4
python3 prepare_realworld_b.py --manifest realworld_b_youtube_manifest.jsonl --output-dir . --verify-only
```

## 运行确定性评测

全部 14,600 道题目采用本地程序评分，不需要 API 密钥或网络连接：

```bash
python3 make_prompts.py --output prompts.jsonl
# 将模型原始输出保存为 predictions.jsonl：{"id": "...", "predicted_answer": "...", "capped": false}
python3 evaluate_spheraqa.py --predictions predictions.jsonl --output summary.json --show-tasks
```

通过 `--subset`（`all` / `core` / `realworld_a` / `realworld_b`）和 `--level`（`all` / `L1` / `L2` / `L3`）筛选评测子集。运行评分器单元测试与参考答案自检：

```bash
python3 tests/test_scorer.py
```

## 许可与署名

评测代码与工具脚本采用 [Apache-2.0](LICENSE) 许可。各类源音频的已有许可与署名要求见 [LICENSE.md](LICENSE.md) 与 [ATTRIBUTION.md](ATTRIBUTION.md)。
