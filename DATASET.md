# SpheraQA Dataset Specification

SpheraQA evaluates spatial-audio perception, multi-source relations, and higher-order spatial reasoning on **14,600 English questions** spanning a uniform **3-level × 18-task** taxonomy. Every question is scored deterministically by `evaluate_spheraqa.py` without external judge models.

## Subsets

1. **`SpheraQA-Core` (9,000 questions, 4,323 recordings, 17.21 h)**
   - Exactly **500 questions per canonical task** across all 18 tasks (`3,000` per level).
   - Combines simulated FOA scenes (`6,640`), controlled propagation/causal FOA scenes (`932`), STARSS23 (`1,339`), and LOCATA (`89`) recordings, all in 16 kHz 4-channel `ACN/SN3D` float32 WAV format.
2. **`SpheraQA-RealWorld-A` (3,200 questions, 844 recordings, 4.63 h)**
   - Captured with Zoom H3-VR microphones across four acoustic environments (`small_indoor`, `medium_indoor`, `large_indoor`, `quiet_outdoor`).
   - Covers 11 of the 18 canonical tasks (`2,960` four-way multiple-choice + `240` numeric fill-in-the-blank questions).
3. **`SpheraQA-RealWorld-B` (2,400 questions, 885 clips, 3.06 h)**
   - Sourced from YouTube 360° four-channel Ambisonics audio tracks with three-annotator consensus spatial labels.
   - Covers 6 of the 18 canonical tasks (all four-way multiple-choice).
   - For copyright compliance, raw YouTube audio is not redistributed; the release includes `realworld_b_youtube_manifest.jsonl`, English-cleaned `realworld_b_consensus_annotations.jsonl`, and `prepare_realworld_b.py`.

## Record Fields (`spheraqa.jsonl`)

| Field | Description |
| --- | --- |
| `id` | Unique canonical identifier (`spheraqa_{core,rwa,rwb}_{task}_{index}`) |
| `subset` | `SpheraQA-Core`, `SpheraQA-RealWorld-A`, or `SpheraQA-RealWorld-B` |
| `split` | `test` |
| `level` | `L1`, `L2`, or `L3` |
| `task` | One of the 18 canonical task identifiers |
| `sub_metric` | Fine-grained metric or diagnostic tag inside `task` |
| `domain` | Source recording/simulation domain |
| `recording_id` | SHA-256 of the 16 kHz 4-channel WAV waveform |
| `audio_path` | Relative WAV path (`audio/core/...`, `audio/realworld_a/...`, `audio/realworld_b/...`) |
| `format` | Expected answer format |
| `question` | Complete English prompt including coordinate convention and output format instructions |
| `options` | List of `{"label", "text"}` for multiple-choice items; empty list otherwise |
| `answer` | Readable reference answer |
| `scoring` | Deterministic scoring rule dictionary consumed by `evaluate_spheraqa.py` |

Optional grouping keys for causal diagnostics (`block_id`, `view`, `equal_w_group_id`, `equal_w_variant`, `pair_group_id`, `target_speaker_slot`) and scene metadata (`scene_env`, `clip_id`, `source_labels`) are included where applicable.

## Scoring Modes

`evaluate_spheraqa.py` implements nine deterministic rules:

- `choice`: single-letter option matching with negation filtering and `<think>` stripping.
- `categorical`: exact/synonym matching for closed labels (`left`/`right`, `front`/`back`, `up`/`down`, `near`/`far`, `moving`/`stationary`).
- `pair_choice`: pairwise distance or elevation ordering between two named sources.
- `navigation`: four-way listener turning command (`front`, `left`, `right`, `back`).
- `integer`: exact active source count parsing.
- `scalar`: numeric comparison with unit normalization (`cm` to `m`, directional sign hints). Default tolerances: `20°` azimuth (circular), `10°` elevation, `1.0 m` distance.
- `json_coords`: joint azimuth/elevation/distance JSON check using the same tolerances.
- `trajectory`: JSON trajectory check enforcing motion-type match (`static` vs `dynamic`), strictly increasing timestamps, and per-point 3D polar tolerances.
- `wer_threshold`: normalized word-error-rate threshold with length cap and competing-speaker margin.

All accuracy metrics report cluster-bootstrap 95% confidence intervals grouped by recording or causal pair ID.

## Audio Specification

- Format: 16 kHz, 4-channel, IEEE float32 WAV
- Channel order: **ACN/SN3D** (`W, Y, Z, X`)
- Coordinate convention: listener at `(0, 0, 0)` facing `+X`; azimuth `0°` front, `+90°` left, `-90°` right, `±180°` back; elevation `0°` ear-level, `+90°` up, `-90°` down; distance in meters.
