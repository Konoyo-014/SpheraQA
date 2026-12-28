# SpheraQA

[简体中文](README_zh.md)

SpheraQA is an English spatial-audio understanding benchmark organized under a unified **3-level × 18-task** taxonomy. It contains **14,600 questions** evaluated strictly with deterministic Python rules (zero external LLM judge APIs required), covering three complementary subsets:

| Subset | Questions | Recordings | Audio format & distribution |
| --- | ---: | ---: | --- |
| `SpheraQA-Core` | 9,000 | 4,323 | 16 kHz 4-ch FOA (`ACN/SN3D`), redistributed as verified archives on ModelScope |
| `SpheraQA-RealWorld-A` | 3,200 | 844 | 16 kHz 4-ch FOA (`ACN/SN3D`), Zoom H3-VR recordings, redistributed on ModelScope |
| `SpheraQA-RealWorld-B` | 2,400 | 885 | 16 kHz 4-ch FOA (`ACN/SN3D`), YouTube 360° metadata, consensus annotations, and extraction script |
| **Total** | **14,600** | **6,052** | All subsets share one coordinate system and deterministic evaluator |

## Taxonomy (3 Levels × 18 Tasks)

| Level | Canonical `task` | Core | RealWorld-A | RealWorld-B | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| L1 — Spatial Perception | `l1_continuous_doa_distance` | 500 | 380 | 400 | 1,280 |
| L1 — Spatial Perception | `l1_polar_coords_and_trajectory` | 500 | 0 | 0 | 500 |
| L1 — Spatial Perception | `l1_directional_hemifield` | 500 | 280 | 400 | 1,180 |
| L1 — Spatial Perception | `l1_source_count_and_acoustics` | 500 | 140 | 0 | 640 |
| L1 — Spatial Perception | `l1_motion_state` | 500 | 200 | 400 | 1,100 |
| L1 — Spatial Perception | `l1_motion_direction_3d` | 500 | 200 | 0 | 700 |
| L2 — Multi-Source Relations | `l2_location_given_identity` | 500 | 400 | 400 | 1,300 |
| L2 — Multi-Source Relations | `l2_identity_given_location` | 500 | 0 | 0 | 500 |
| L2 — Multi-Source Relations | `l2_target_speech_transcription` | 500 | 0 | 0 | 500 |
| L2 — Multi-Source Relations | `l2_pairwise_distance_and_elevation` | 500 | 400 | 400 | 1,300 |
| L2 — Multi-Source Relations | `l2_relative_direction_and_navigation` | 500 | 0 | 0 | 500 |
| L2 — Multi-Source Relations | `l2_spatiotemporal_order_and_interval` | 500 | 400 | 0 | 900 |
| L3 — Higher-Order Reasoning | `l3_controlled_yaw_and_bearing` | 500 | 0 | 0 | 500 |
| L3 — Higher-Order Reasoning | `l3_causal_height_and_equal_w` | 500 | 0 | 0 | 500 |
| L3 — Higher-Order Reasoning | `l3_counterfactual_listener_rotation` | 500 | 400 | 400 | 1,300 |
| L3 — Higher-Order Reasoning | `l3_counterfactual_source_intervention` | 500 | 0 | 0 | 500 |
| L3 — Higher-Order Reasoning | `l3_multihop_spatiotemporal_reasoning` | 500 | 200 | 0 | 700 |
| L3 — Higher-Order Reasoning | `l3_physical_consistency_and_abduction` | 500 | 200 | 0 | 700 |
| **Total** | **18 canonical tasks** | **9,000** | **3,200** | **2,400** | **14,600** |

See [DATASET.md](DATASET.md) for field specifications, coordinate conventions, scoring tolerances, and RealWorld-B reproduction details.

## Quick start (download & prepare audio)

Dataset archives and question manifests are hosted on [ModelScope](https://modelscope.cn/datasets/Konoyo/SpheraQA).

```bash
python3 -m pip install "modelscope>=1.40.3" numpy scipy soundfile
modelscope download Konoyo/SpheraQA --repo-type dataset --local-dir . \
  --include spheraqa.jsonl media.jsonl audio_parts.json \
  realworld_b_youtube_manifest.jsonl realworld_b_consensus_annotations.jsonl "audio/parts/*"
python3 prepare_audio.py
```

Verify an existing extraction without unpacking again:

```bash
python3 prepare_audio.py --verify-only
```

### RealWorld-B (YouTube 360° FOA)

Third-party YouTube audio tracks are **not** redistributed in this repository or on ModelScope. Use `prepare_realworld_b.py` (requires `yt-dlp` and `ffmpeg`) to fetch, slice, and resample the 885 clips listed in `realworld_b_youtube_manifest.jsonl` directly from their original sources:

```bash
python3 -m pip install yt-dlp
python3 prepare_realworld_b.py --manifest realworld_b_youtube_manifest.jsonl --output-dir . --workers 4
python3 prepare_realworld_b.py --manifest realworld_b_youtube_manifest.jsonl --output-dir . --verify-only
```

## Run deterministic evaluation

All 14,600 questions use local programmatic scoring (no API keys or network calls):

```bash
python3 make_prompts.py --output prompts.jsonl
# Run your model to produce predictions.jsonl with {"id": "...", "predicted_answer": "...", "capped": false}
python3 evaluate_spheraqa.py --predictions predictions.jsonl --output summary.json --show-tasks
```

Filter by subset (`core`, `realworld_a`, `realworld_b`, or `all`) or level (`L1`, `L2`, `L3`, or `all`) by passing `--subset` and `--level` to both `make_prompts.py` and `evaluate_spheraqa.py`.

Run the built-in unit tests and gold-answer self-check:

```bash
python3 tests/test_scorer.py
```

## Coordinate convention

All waveforms are 16 kHz, 4-channel **ACN/SN3D** First-Order Ambisonics ordered **`W, Y, Z, X`**. The listener sits at the origin facing `+X` (`0°` azimuth), `+Y` is left (`+90°`), `-Y` is right (`-90°`), `-X` is behind (`±180°`), and `+Z` is up (`+90°` elevation). Distances are in meters.

## License and attribution

Software and evaluation scripts are released under [Apache-2.0](LICENSE). Source audio terms and attributions for FSD50K, FLEURS, STARSS23, LOCATA, AISHELL, Zoom H3-VR recordings, and YouTube 360° metadata are detailed in [LICENSE.md](LICENSE.md) and [ATTRIBUTION.md](ATTRIBUTION.md).
