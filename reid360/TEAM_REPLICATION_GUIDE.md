# ReID-360 Benchmark: Zero-Manual-Work Team Replication Guide & AI Agent Blueprint (Market-1501 & DukeMTMC-reID)

> **How to use this file**:
> Your teammates only have `Datasets/SAIVT-SoftBio` in their workspace (no crops, no repos, no weights, no scripts).
> **You only need to send them this single file (`TEAM_REPLICATION_GUIDE.md`)**.
> They simply tell their coding agent:
> - **Teammate A (Market-1501)**: *"Read `TEAM_REPLICATION_GUIDE.md` and execute the complete **Market-1501 Track** from Stage 0 to Stage 5 exactly as specified."*
> - **Teammate B (DukeMTMC-reID)**: *"Read `TEAM_REPLICATION_GUIDE.md` and execute the complete **DukeMTMC-reID Track** from Stage 0 to Stage 5 exactly as specified."*

---

## Part 1: Executive Summary (What Was Asked, What Was Built, & MSMT17 Reference Results)

### 1.1 Project Objective (`ReID-360: Topology-Aware Multi-Camera Person Re-Identification`)
Standard Person Re-Identification (Re-ID) searches **blindly across every camera in the building** (`C' != C`). When a person leaves Camera $C$, comparing against all 7 other cameras wastes compute on physically unreachable zones and lets **look-alike distractors** at the other end of the building outscore the true person (causing Rank-1 false matches).

Our FYP (**ReID-360**) solves this by combining **deep tracklet embeddings** with the **physical camera floorplan topology** extracted from **Figure 3** of the SAIVT-SoftBio dataset paper (`Datasets/SAIVT-SoftBio/Bialkowski2012.pdf`, page 3):
1. **Mode A — Next-Camera Handoff Search**: When a person transitions out of Camera $C$, search **only** its 1-hop physical neighbor cameras (`ADJACENCY_1HOP[C]`), pruning **`-57.52%`** of the gallery (`673.7 -> 286.2` candidates on average, and **`-83.1%`** for bottleneck Camera 4) and rescuing `36` to `59` failed global queries per model.
2. **Mode B — Tiered Search (1-Hop Neighbors First $\rightarrow$ Global Fallback)**: Search 1-hop neighbor cameras first; if top-1 cosine similarity $\ge \tau$, accept immediately; otherwise fall back to global search across all 7 other cameras.

To evaluate cross-domain generalization onto unseen indoor surveillance cameras (`SAIVT-SoftBio Uncontrolled`, `152` subjects, `8` cameras), our 3-person team split the benchmark across 3 source training datasets under the **exact same protocol** (`batch_size = 16`, same `33,419` YOLO26l person crops $\rightarrow$ `787` tracklets, `786` valid queries):
- **Track 1 (Completed Reference Baseline)**: **MSMT17** pretrained weights (`num_class=1041`, `camera_num=15`).
- **Track 2 (Teammate A)**: **Market-1501** pretrained weights (`num_class=751`, `camera_num=6`).
- **Track 3 (Teammate B)**: **DukeMTMC-reID** pretrained weights (`num_class=702`, `camera_num=8`).

---

### 1.2 MSMT17 Reference Leaderboard (Completed Baseline for Team Comparison)

#### A. Blind Global Cross-Camera Search (`786` Valid Queries, `batch_size = 16`, RTX 3050 Ti Laptop GPU)
| Rank | Model ID | Family & Variant | Input Size | Emb Dim | Visual Params | FPS | Peak VRAM (Alloc) | Rank-1 | Rank-5 | Rank-10 | mAP |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `transreid_ssl_vit_base_ics` | TransReID-SSL (`ViT-B/16+ICS`) | `384×128` | `768-D` | `88.44M` | `87.58` | `522.76 MB` | **`86.77%`** | **`96.69%`** | **`98.35%`** | **`71.95%`** |
| **2** | `clipreid_vit_b_16_sie_olp` | CLIP-ReID (`ViT-B-16 SIE+OLP`) | `256×128` | `1280-D` | `86.22M` | `81.91` | `664.15 MB` | `80.66%` | `92.88%` | `95.29%` | `61.95%` |
| **3** | `clipreid_vit_b_16` | CLIP-ReID (`ViT-B-16`) | `256×128` | `1280-D` | `86.14M` | `138.74` | `601.44 MB` | `79.90%` | `93.89%` | `97.58%` | `61.54%` |
| **4** | `transreid_vit_base` | TransReID (`ViT-B Baseline`) | `256×128` | `768-D` | `85.75M` | `146.68` | `425.83 MB` | `79.01%` | `93.13%` | `95.29%` | `57.47%` |
| **5** | `transreid_vit_jpm_sie` | TransReID (`ViT-B JPM+SIE`) | `256×128` | `3840-D` | `100.01M` | `80.19` | `530.04 MB` | `77.48%` | `92.11%` | `95.42%` | `56.98%` |
| **6** | `osnet_ain_x1_0` | OSNet (`AIN-x1.0`) | `256×128` | `512-D` | **`2.17M`** | **`500.77`** | **`184.66 MB`** | `72.14%` | `87.79%` | `91.86%` | `47.64%` |
| **7** | `osnet_ibn_x1_0` | OSNet (`IBN-x1.0`) | `256×128` | `512-D` | **`2.17M`** | `478.60` | `208.74 MB` | `67.56%` | `85.75%` | `91.35%` | `46.48%` |
| **8** | `clipreid_rn50` | CLIP-ReID (`RN50`) | `256×128` | `3072-D` | `38.48M` | `273.65` | `468.29 MB` | `63.99%` | `83.46%` | `89.31%` | `39.61%` |

#### B. Topology-Aware Next-Camera Handoff (`635` Valid Transitions, `-57.52%` Search Space: `673.7 -> 286.2` Candidates)
| Model ID | Blind Global R1 | **Topology 1-Hop R1** | **R1 Gain** | Blind Global R5 → **1-Hop R5** | Blind Global MRR → **1-Hop MRR** | Rescues |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `transreid_ssl_vit_base_ics` | `58.74%` | **`68.35%`** | **`+9.61%`** | `78.74%` → **`87.40%`** | `67.81%` → **`77.26%`** | **`59`** |
| `clipreid_vit_b_16_sie_olp` | `50.08%` | **`57.95%`** | **`+7.87%`** | `69.13%` → **`78.43%`** | `59.13%` → **`67.71%`** | **`49`** |
| `clipreid_vit_b_16` | `47.87%` | **`54.80%`** | **`+6.93%`** | `69.13%` → **`79.84%`** | `57.33%` → **`65.88%`** | **`44`** |
| `transreid_vit_jpm_sie` | `44.57%` | **`51.97%`** | **`+7.40%`** | `65.67%` → **`77.32%`** | `54.45%` → **`63.46%`** | **`46`** |
| `transreid_vit_base` | `43.46%` | **`49.61%`** | **`+6.15%`** | `65.83%` → **`77.01%`** | `53.38%` → **`62.19%`** | **`39`** |
| `osnet_ain_x1_0` | `37.48%` | **`44.41%`** | **`+6.93%`** | `55.91%` → **`66.93%`** | `46.19%` → **`54.86%`** | **`43`** |
| `osnet_ibn_x1_0` | `37.32%` | **`44.41%`** | **`+7.09%`** | `54.49%` → **`65.98%`** | `45.56%` → **`54.40%`** | **`44`** |
| `clipreid_rn50` | `31.18%` | **`36.85%`** | **`+5.67%`** | `47.09%` → **`58.90%`** | `39.30%` → **`47.50%`** | **`36`** |

---

## Part 2: Complete Workspace Organization & Agent Implementation Blueprint

> **For the Coding Agent**: The user's workspace starts with ONLY `Datasets/SAIVT-SoftBio/Uncontrolled`. You must create the exact directory tree, clone the 4 repositories into `Repos/`, download the assigned checkpoints into `weights/`, create the 9 modular Python scripts inside `reid360/benchmark/`, run all 8 models with `batch_size = 16`, and generate all JSON leaderboards, PNG artboards, interactive HTML dashboard, and `reid360/BENCHMARK_REPORT.md`.

### 2.1 Mandatory Directory Tree to Create
```text
<WORKSPACE_ROOT>/
├── Datasets/
│   └── SAIVT-SoftBio/
│       ├── Bialkowski2012.pdf
│       └── Uncontrolled/                      # DO NOT MODIFY THIS FOLDER
│           ├── Subject001..Subject152/
│           │   └── Camera01..Camera08/
│           │       ├── *ROI.xml
│           │       └── SAIVT-SBD-Cam0X-YYYY.jpeg
├── Repos/                                     # Clone official repos here
│   ├── CLIP-ReID/
│   ├── deep-person-reid/
│   ├── TransReID/
│   └── TransReID-SSL/
├── weights/                                   # Download YOLO26l + 8 ReID checkpoints here
│   ├── yolo26l.pt
│   └── <assigned_dataset_checkpoints>.pth
└── reid360/
    ├── BENCHMARK_REPORT.md                    # Complete Markdown report
    └── benchmark/
        ├── detect_yolo_crops.py               # Stage 1: YOLO26l + XML IoU person cropper
        ├── extract_clipreid.py                # Stage 2A: CLIP-ReID extractor (3 variants)
        ├── extract_osnet.py                   # Stage 2B: OSNet extractor (2 variants)
        ├── extract_transreid.py               # Stage 2C: TransReID extractor (3 variants)
        ├── eval_tracklets.py                  # Stage 3: Blind Global cross-camera evaluator
        ├── saivt_topology.py                  # Stage 4A: Figure-3 topology builder & validator
        ├── eval_topology.py                   # Stage 4B: 1-Hop handoff & tiered fallback evaluator
        ├── generate_explainer.py              # Stage 5A: Per-model PNG artboard + 10-tab HTML
        ├── generate_topology_artboard.py      # Stage 5B: Multi-model topology PNG artboard
        ├── sanity_yolo26l.jpg                 # 10-frame YOLO26l sanity contact sheet
        ├── yolo26l_detections.csv             # All 34,109 sampled frames & IoU match logs
        ├── yolo26l_stats.json                 # Detector FPS, VRAM, IoU, detection rate
        ├── yolo26l_crops/                     # 33,419 matched JPEG person crops
        │   └── p{subject:03d}_c{cam}_{frame:04d}.jpg
        ├── saivt_topology.json                # Figure-3 graph, floorplan coords, 636 transitions
        ├── results_leaderboard.json           # Central leaderboard (all 8 models' global metrics)
        ├── topology_leaderboard.json          # Central topology leaderboard (all 8 models)
        ├── visual_explainer.html              # Self-contained 10-tab interactive HTML dashboard
        ├── topology_artboard.png              # 1680x1340 multi-model topology artboard
        ├── clipreid_vit_b_16_artboard.png
        ├── clipreid_vit_b_16_sie_olp_artboard.png
        ├── clipreid_rn50_artboard.png
        ├── osnet_ibn_x1_0_artboard.png
        ├── osnet_ain_x1_0_artboard.png
        ├── transreid_vit_base_artboard.png
        ├── transreid_vit_jpm_sie_artboard.png
        ├── transreid_ssl_vit_base_ics_artboard.png
        └── embeddings/
            └── <model_id>/                    # One subfolder for each of the 8 models
                ├── frame_embeddings.npy       # (33419, D) float32 L2-normalized
                ├── tracklet_embeddings.npy    # (787, D) float32 L2-normalized
                ├── frame_metadata.csv         # subject_id,camera_id,frame_id,crop_file
                ├── tracklet_metadata.csv      # subject_id,camera_id,num_frames
                ├── stats.json                 # GPU, batch_size, params, FPS, peak VRAM
                ├── eval_results.json          # overall, per_camera, camera_pair_matrix, per_query_top_k
                └── topology_eval.json         # latency, tiered_fallback_sweep, next_camera_handoff
```

---

### 2.2 Stage 0 — Environment Setup & Repository Cloning
1. Verify Python virtual environment (`.venv`) has CUDA-enabled PyTorch (`torch.cuda.is_available() == True`).
2. Install required packages into `.venv`:
   ```powershell
   pip install ultralytics gdown yacs timm scikit-image tqdm ftfy regex opencv-python pillow matplotlib
   ```
3. Clone the 4 repositories into `Repos/`:
   ```powershell
   mkdir Repos -ErrorAction SilentlyContinue
   git clone https://github.com/Syliz517/CLIP-ReID.git Repos/CLIP-ReID
   git clone https://github.com/KaiyangZhou/deep-person-reid.git Repos/deep-person-reid
   git clone https://github.com/damo-cv/TransReID.git Repos/TransReID
   git clone https://github.com/damo-cv/TransReID-SSL.git Repos/TransReID-SSL
   ```

---

### 2.3 Stage 1 — YOLO26l Person Detection (`reid360/benchmark/detect_yolo_crops.py`)

#### Exact Rules for `detect_yolo_crops.py`:
- **Frame Regex**: `^SAIVT-SBD-Cam0?([1-8])-(\d+)\.jpeg$` (case-insensitive).
- **XML Parsing**: Glob `Datasets/SAIVT-SoftBio/Uncontrolled/Subject*/Camera*/*ROI.xml`. Extract `pid = int(parts[-3].replace("Subject", ""))` and `camid = int(parts[-2].replace("Camera", ""))`. For each `<ROI image="..." l="..." t="..." r="..." b="..."/>`, store `(img_path, (l, t, r, b))` keyed by `frame_num`.
- **Deterministic Sampling (`max_per_group = 50`)**:
  ```python
  if max_per_group > 0 and n_frames > max_per_group:
      indices = [round(i * (n_frames - 1) / (max_per_group - 1)) for i in range(max_per_group)]
      selected = [sorted_frames[i] for i in indices]
  else:
      selected = sorted_frames
  ```
  This deterministically produces **`34,109` sampled frames** across `1,216` `(subject, camera)` groups (`788` non-empty groups).
- **YOLO26l Inference & Multi-Person IoU Disambiguation**:
  - Load `weights/yolo26l.pt` via `ultralytics.YOLO` onto `cuda:0`.
  - Do 1 warmup `model.predict` on a dummy `(576, 704, 3)` image, then `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats(0)`.
  - Run `model.predict(batch_imgs, classes=[0], conf=args.conf, imgsz=640, device=0, verbose=False)` with `batch_size = 16`.
  - For each frame, compute IoU between every detected YOLO person box and the clamped ground-truth XML ROI box. Pick the box with highest IoU. If `best_iou >= args.min_iou` (`0.20`), crop `bgr_img[bt:bb, bl:br]` and save as `p{subject_id:03d}_c{camera_id}_{frame_id:04d}.jpg` with JPEG quality `95`.
- **Commands to Run**:
  1. **10-Frame Sanity Check**:
     ```powershell
     python reid360/benchmark/detect_yolo_crops.py --sanity_test --batch_size 16 --conf 0.25 --min_iou 0.30
     ```
     Saves `reid360/benchmark/sanity_yolo26l.jpg` (a `2×5` contact sheet drawing green XML boxes, red selected YOLO target boxes, and yellow dashed ignored bystander boxes).
  2. **Full Dataset Run (`34,109` frames $\rightarrow$ `33,419` matched crops)**:
     ```powershell
     python reid360/benchmark/detect_yolo_crops.py --max_per_group 50 --batch_size 16 --conf 0.15 --min_iou 0.20
     ```
     Saves `33,419` crops (`97.98%` detection rate, `787` tracklets covering `152/152` subjects), `reid360/benchmark/yolo26l_detections.csv` (`subject_id,camera_id,frame_id,crop_file,matched,num_yolo_persons,iou,conf,yolo_l,yolo_t,yolo_r,yolo_b,xml_l,xml_t,xml_r,xml_b`), and `reid360/benchmark/yolo26l_stats.json`.

---

### 2.4 Stage 2 — Feature Extraction & Tracklet Pooling (`extract_clipreid.py`, `extract_osnet.py`, `extract_transreid.py`)

#### Critical Technical Fixes Required in the Extraction Scripts
1. **PyTorch 2.x Compatibility for `Repos/TransReID` (`torch._six` removal)**:
   Before importing `config` or `model.make_model` from `Repos/TransReID`, inject this shim in `extract_transreid.py`:
   ```python
   import collections.abc, sys, types
   if "torch._six" not in sys.modules:
       six_mod = types.ModuleType("torch._six")
       six_mod.container_abcs = collections.abc
       six_mod.string_classes = (str, bytes)
       six_mod.int_classes = (int,)
       six_mod.FileNotFoundError = FileNotFoundError
       sys.modules["torch._six"] = six_mod
   ```
2. **YACS `None` Config Key Fix (for `cnn_clipreid.yml` & TransReID YAML files)**:
   ```python
   from yacs.config import CfgNode as CN
   with open(cfg_path, "r", encoding="utf-8") as f:
       file_cfg = CN.load_cfg(f)
   for k in [key for key, val in list(file_cfg.items()) if val is None]:
       del file_cfg[k]
   cfg.merge_from_other_cfg(file_cfg)
   ```
3. **Bypassing Missing Local ImageNet Pretrain Path in `TransReID`**:
   When merging config options in `extract_transreid.py`, always pass `"MODEL.PRETRAIN_CHOICE", "none"` before calling `make_model(cfg, num_class=args.num_class, camera_num=args.camera_num, view_num=1)`, and then load the `.pth` checkpoint state dict directly (stripping `"module."` prefix and ignoring `classifier.*`, `base.fc.*`, `base.head.*` if class count differs).
4. **Neutralizing `SIE_CAMERA=True` on Unseen SAIVT Cameras**:
   When a model uses camera Side Information Embeddings (`clipreid_vit_b_16_sie_olp` has `model.cv_embed` and `transreid_vit_jpm_sie` has `model.base.sie_embed`), the training camera IDs (6 cameras in Market-1501, 8 outdoor cameras in DukeMTMC) do not map to SAIVT's 8 indoor cameras. Immediately after loading the checkpoint, neutralize the camera embedding table to its mean across training cameras and pass `cam_label = torch.zeros(B, dtype=torch.long, device="cuda:0")`:
   ```python
   # For CLIP-ReID (vit_b_16_sie_olp):
   if getattr(cfg.MODEL, "SIE_CAMERA", False) and hasattr(model, "cv_embed"):
       with torch.no_grad():
           model.cv_embed.data[:] = model.cv_embed.data.mean(dim=0, keepdim=True)

   # For TransReID (vit_jpm_sie):
   if getattr(cfg.MODEL, "SIE_CAMERA", False) and hasattr(model.base, "sie_embed"):
       with torch.no_grad():
           model.base.sie_embed.data[:] = model.base.sie_embed.data.mean(dim=0, keepdim=True)
   ```
5. **Direct OSNet Loading Without Installing Cython `torchreid`**:
   In `extract_osnet.py`, load `Repos/deep-person-reid/torchreid/models/osnet.py` (`osnet_ibn_x1_0`) or `osnet_ain.py` (`osnet_ain_x1_0`) directly via `importlib.util.spec_from_file_location`, instantiate with `pretrained=False`, and load all non-classifier tensors from the `.pth` checkpoint.
6. **Tracklet Pooling & `stats.json` Schema**:
   - Sort matched rows from `yolo26l_detections.csv` by `(subject_id, camera_id, frame_id)`.
   - Extract frame features $\rightarrow$ L2-normalize row-wise (`frame_embeddings.npy`, shape `(33419, D)`).
   - Group frame indices by `(subject_id, camera_id)` $\rightarrow$ `np.mean(frame_embs[idxs], axis=0)` $\rightarrow$ L2-normalize row-wise (`tracklet_embeddings.npy`, shape `(787, D)`).
   - Save `frame_metadata.csv` (`subject_id,camera_id,frame_id,crop_file`), `tracklet_metadata.csv` (`subject_id,camera_id,num_frames`), and `stats.json`:
     ```json
     {
       "family": "CLIP-ReID | OSNet | TransReID",
       "variant": "vit_b_16 | vit_b_16_sie_olp | rn50 | osnet_ibn_x1_0 | osnet_ain_x1_0 | vit_base | vit_jpm_sie | vit_ssl_ics",
       "weights": "<checkpoint_filename>.pth",
       "gpu_name": "<torch.cuda.get_device_name(0)>",
       "batch_size": 16,
       "input_size": [256, 128],
       "embedding_dim": 768,
       "total_params_M": 90.01,
       "visual_params_M": 88.44,
       "checkpoint_MB": 343.42,
       "num_frames": 33419,
       "num_tracklets": 787,
       "num_subjects": 152,
       "pure_gpu_infer_sec": 381.575,
       "total_wall_sec": 398.264,
       "ms_per_image_infer": 11.418,
       "fps_infer": 87.58,
       "fps_wall": 83.91,
       "peak_vram_allocated_MB": 522.76,
       "peak_vram_reserved_MB": 676.0
     }
     ```

---

### 2.5 Stage 3 — Blind Global Cross-Camera Evaluator (`reid360/benchmark/eval_tracklets.py`)
- For each tracklet query $i$ with `(pid_q, cam_q)`:
  - Gallery = all tracklets with `cams != cam_q` (strictly cross-camera).
  - Rank gallery by cosine similarity `sim_matrix = embs @ embs.T`.
  - If `pid_q` has zero matches in `cams != cam_q` (which happens for 1 tracklet: `Subject 22, Camera 4`), add to `excluded_queries` and skip from metric averaging (`786` valid queries).
  - Compute Average Precision (`AP`) and CMC curve (`Rank-1..20`), per-camera breakdown (`Cam 1..8`), pairwise `camera_pair_matrix` (`c1_to_c2`, etc.), and `per_query_top_k` (storing the top-10 gallery matches with `rank, subject_id, camera_id, score, is_match, rep_crop`, where `rep_crop` is the middle frame crop of that tracklet).
- Save `reid360/benchmark/embeddings/<model_id>/eval_results.json` and upsert the model summary into `reid360/benchmark/results_leaderboard.json`.

---

### 2.6 Stage 4 — Shared SAIVT Figure-3 Topology & Topology Evaluator (`saivt_topology.py` & `eval_topology.py`)

#### Exact Topology Specification (`reid360/benchmark/saivt_topology.py`)
Use this exact physical 1-hop adjacency dictionary and floorplan coordinate specification (extracted from Figure 3 of Bialkowski et al., 2012, p. 3) so all team artboards and HTML floorplans render identically:

```python
CAMERA_ADJACENCY = {
    1: [5, 6, 7],
    2: [3, 5, 8],
    3: [2, 4, 8],
    4: [3],
    5: [1, 2, 7, 8],
    6: [1, 7],
    7: [1, 5, 6],
    8: [2, 3, 5],
}

FLOORPLAN_LAYOUT = {
    "canvas_width": 1000,
    "canvas_height": 460,
    "building_rect": [90, 80, 900, 390],
    "elevators_rect": [90, 265, 225, 390],
    "entrances": [
        {"name": "West Entrance", "from": [25, 220], "to": [90, 220], "cameras": [7, 6, 1]},
        {"name": "North Entrance", "from": [540, 20], "to": [540, 80], "cameras": [5]},
        {"name": "East Entrance", "from": [965, 220], "to": [900, 220], "cameras": [4, 3]},
    ],
    "cameras": {
        "1": {"id": 1, "x": 180, "y": 110, "yaw_deg": 62, "fov_deg": 56, "radius": 235, "color": "#ef4444", "zone": "Left Foyer (Upper)"},
        "2": {"id": 2, "x": 425, "y": 355, "yaw_deg": -38, "fov_deg": 56, "radius": 225, "color": "#f59e0b", "zone": "Center Lounge (South)"},
        "3": {"id": 3, "x": 675, "y": 110, "yaw_deg": 122, "fov_deg": 56, "radius": 235, "color": "#84cc16", "zone": "Right Foyer"},
        "4": {"id": 4, "x": 850, "y": 110, "yaw_deg": 146, "fov_deg": 52, "radius": 215, "color": "#10b981", "zone": "East Entrance Door"},
        "5": {"id": 5, "x": 540, "y": 110, "yaw_deg": 110, "fov_deg": 58, "radius": 240, "color": "#06b6d4", "zone": "North Entrance Lobby"},
        "6": {"id": 6, "x": 200, "y": 355, "yaw_deg": -60, "fov_deg": 56, "radius": 225, "color": "#3b82f6", "zone": "Left Foyer (Lower)"},
        "7": {"id": 7, "x": 125, "y": 215, "yaw_deg": 2, "fov_deg": 58, "radius": 245, "color": "#a855f7", "zone": "West Entrance Door"},
        "8": {"id": 8, "x": 575, "y": 245, "yaw_deg": 175, "fov_deg": 56, "radius": 230, "color": "#ec4899", "zone": "Central Corridor"},
    },
}
```
- Parse `*ROI.xml` files to sort each subject's camera appearances chronologically by `(min_frame, max_frame, cam_id)`, producing `636` consecutive transitions (`625 / 636 = 98.27%` follow 1-hop edges in `CAMERA_ADJACENCY`), and save to `reid360/benchmark/saivt_topology.json`.

#### Exact Topology Evaluation Logic (`reid360/benchmark/eval_topology.py`)
1. **Next-Camera Handoff (`635` valid transitions where both `(pid, from_cam)` and `(pid, to_cam)` exist in the `787` tracklets)**:
   - For transition `(pid, cq -> cnxt)` with query index `qi = idx_map[(pid, cq)]` and target index `ti = idx_map[(pid, cnxt)]`:
   - **Blind Global Pool**: `mask_g = (cams != cq) & ((pids != pid) | (all_idx == ti))` (all other subjects in `C' != cq` plus the exact target tracklet `ti`; other sightings of `pid` in other cameras are excluded as junk). Average pool size = `673.7` candidates.
   - **Topology 1-Hop Pool**: If `cnxt in adj[cq]`, `mask_n = np.isin(cams, adj[cq]) & ((pids != pid) | (all_idx == ti))` (average pool size = `286.2` candidates, **`-57.52%` search space**); otherwise fall back to `mask_g`.
   - Record **Rank-1, Rank-5, Rank-10, MRR** (`1.0 / rank`), per-camera handoff summary, and **"Topology Rescue" cases** (where Global Rank of `ti` $> 1$ because Global Rank #1 picked an unreachable distractor in `cam not in adj[cq]`, while Topology 1-Hop ranked `ti` at **Rank #1**).
2. **Tiered Search (`1-Hop First -> Global Fallback`)**:
   - Sweep `TAU_SWEEP = [0.00, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.93, 0.94, 0.945, 0.95, 0.96]`.
   - For each valid query $i$ (`786` queries), compute neighbor similarities `sc_n = sim_matrix[i, gal_n]`. If `sc_n.max() >= tau`, promote all neighbor candidates with `score >= tau` to the top of the ranking (counting only `len(gal_n)` candidates searched); else fall back to global search (`len(gal_g)` candidates searched).
   - Select `recommended_operating_point` as the lowest `tau > 0` whose Rank-1 is within `0.30%` of Global Rank-1 (`tau = 0.00`).
3. Save `reid360/benchmark/embeddings/<model_id>/topology_eval.json` and update `reid360/benchmark/topology_leaderboard.json`.

---

### 2.7 Stage 5 — Visual Artboards & Self-Contained 10-Tab HTML Dashboard (`generate_explainer.py` & `generate_topology_artboard.py`)

#### A. Per-Model Visual Retrieval Artboard (`<model_id>_artboard.png`, `1640×1350` dark theme `#0f1117`)
For each of the 8 models, `generate_explainer.py` renders a `1640×1350` Pillow PNG with:
1. **Top Header Banner**: Model display name, dataset badge (`Market-1501` or `DukeMTMC-reID`), embedding dimension (`D`), and 4 KPI boxes (**Rank-1**, **Rank-5**, **Rank-10**, **mAP**).
2. **Band 1 — How Tracklet Embeddings Are Built**:
   - Shows 5 evenly spaced YOLO26l crops from `Case 1` (e.g., `Subject 001 | Cam 1`), each with its `sim_to_mean` score and a **64-dim Blue/White/Orange barcode fingerprint** (mapping the first 64 dimensions of the L2-normalized vector to Blue = negative, White = `0`, Orange = positive).
   - An arrow into a **"Mean Pool + L2 Norm"** box $\rightarrow$ the resulting **1 Tracklet Embedding** card with its 64-dim barcode fingerprint.
3. **Bands 2, 3, 4 — Three Real Query vs Top-5 Cross-Camera Match Rows**:
   - **Case 1 — Clean Rank-1 Hit**: Query card on the left (`BLUE` border) vs Top-5 retrieved cross-camera tracklets (`GREEN` border `#1 MATCH` for true person, `RED` border `#k WRONG` for distractors), showing crop image, Subject ID, Camera ID, Cosine Similarity, and 64-dim barcode fingerprint.
   - **Case 2 — Rank-5 Recovery**: A query where Rank #1 was a distractor (`RED`), but Rank #2–#5 recovered the true person (`GREEN`).
   - **Case 3 — Hard Look-Alike (Camera 4)**: A challenging query from steep overhead Camera 4 showing why look-alike clothing causes global errors.

#### B. Multi-Model Topology Artboard (`topology_artboard.png`, `1680×1340` dark theme)
`generate_topology_artboard.py` renders:
1. **Top Header Banner**: Title + 4 KPI cards (`1-Hop Coverage 98.3%`, `Search Saved -57.5%`, `Handoff R1 Gain`, `Tiered R1`).
2. **Middle-Left Panel (`795×495`) — SAIVT-SoftBio Figure-3 Architectural Floorplan**:
   - Draws the building rectangle, elevator block, 3 entrance arrows (`West`, `North`, `East`), translucent colored FOV cones for `C1..C8` using `FLOORPLAN_LAYOUT`, white 1-hop adjacency edges labeled with real transition counts (`101`, `99`, `100`, etc.), and the 1-hop adjacency array box at the bottom.
3. **Middle-Right Panel (`831×495`) — Global vs Topology 1-Hop Comparison Bars for All 8 Models**:
   - Paired horizontal bars for every model comparing **Blind Global Rank-1 (gray)** vs **Topology 1-Hop Rank-1 (green)** with `+delta%`, Rank-5, query latency (`us`), and Tiered search Rank-1.
4. **Bottom Panel — Two Real "Topology Rescue" Visual Proof Rows**:
   - Side-by-side cards showing **QUERY (`Cam C`)** $\rightarrow$ **GLOBAL #1 WRONG (`Unreachable Cam`)** in red $\rightarrow$ **TOPO #1 MATCH (`1-Hop Neighbor Cam`)** in green.

#### C. Self-Contained 10-Tab Interactive HTML (`visual_explainer.html`)
`generate_explainer.py` also outputs a single self-contained HTML file (all crop thumbnails base64-encoded as `data:image/jpeg;base64,...` and all vector barcodes rendered as inline `<svg>`) with **10 interactive tabs**:
- **Tab 1 — `Compare All Models`**:
  - Full 8-model accuracy + speed + VRAM leaderboard table.
  - Per-camera (`Cam 1..8`) Rank-1 & mAP comparison table across all 8 models.
  - Side-by-side visual query comparison showing how all 8 models rank the same query.
- **Tab 2 — `Topology-Aware Search`**:
  - Interactive SVG Figure-3 floorplan with FOV cones and transition counts.
  - 8-model Next-Camera Handoff comparison table (Global vs Topology 1-Hop Rank-1/5/10/MRR, candidates, latency, rescues).
  - Tiered 1-Hop $\rightarrow$ Global Fallback threshold sweep table ($\tau \in [0.00 .. 0.96]$).
  - Visual "Topology Rescue" cards for every model.
- **Tabs 3 to 10 — Individual Model Deep-Dive Tabs** (one tab per model showing its pipeline diagram, per-camera table, and Case 1 / Case 2 / Case 3 visual cards).

---

## Part 3: Track-Specific Checkpoints & Commands for Teammate A (**Market-1501 Weights**)

> **Teammate A (`Market-1501` Track)**: All models use `num_class = 751` and `camera_num = 6` (except OSNet which ignores classifier head at inference).

### 3.1 Official Market-1501 Checkpoints to Download into `weights/`
Run this Python snippet to download and verify all 8 Market-1501 checkpoints via `gdown`:

```python
import os, gdown, torch

os.makedirs("weights", exist_ok=True)
MARKET_CKPTS = {
    # 1. CLIP-ReID (num_class=751, camera_num=6)
    "weights/Market_clipreid_ViT-B-16.pth": "1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7",
    "weights/Market_clipreid_ViT-B-16_SIE_OLP.pth": "1K32xrosw0gPrxYCWXER81mhWObEW5-d4",
    "weights/Market_clipreid_RN50.pth": "1sBqCr5LxKcO9J2V0IvLQPb0wzwVzIZUp",
    # 2. OSNet (512-D, Market-1501 trained cross-domain checkpoints)
    "weights/osnet_ibn_x1_0_market1501.pth": "1uWW7_z_IcUmRNPqQOrEBdsvic94fWH37",
    "weights/osnet_ain_x1_0_market1501.pth": "14bNFGm0FhwHEkEpYKqKiDWjLNhXywFAd",
    # 3. TransReID & TransReID-SSL (num_class=751, camera_num=6)
    "weights/Market_transreid_vit_base.pth": "1crYsKRrW4eUq6abT4KK8_atMLFsbq56W",
    "weights/Market_transreid_vit_jpm_sie.pth": "11p4RjmpCGGAS-876VEt7OoFrUeHTUlyO",
    "weights/Market_transreid_ssl_vit_base_ics.pth": "1wELRg_fCrgYCD3A3kUU7KJd-D_YSknQ_",
}

for dst, fid in MARKET_CKPTS.items():
    if not os.path.isfile(dst):
        print(f"Downloading {dst} ...")
        gdown.download(id=fid, output=dst, quiet=False)
    sd = torch.load(dst, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    print(f"[OK] {dst} ({os.path.getsize(dst)/(1024*1024):.2f} MB) | keys: {len(sd)}")
```

### 3.2 Config & Shape Notes for Market-1501 Checkpoints
- **Auto-detecting `camera_num` and `num_class` from checkpoint tensors**:
  - In `extract_clipreid.py`: inspect `sd["cv_embed"].shape[0]` if `"cv_embed"` is in `sd` (automatically sets `camera_num` and `SIE_CAMERA=True`), and inspect `sd["classifier.weight"].shape[0]` for `num_class` (`751` for Market-1501). Note: if `Market_clipreid_ViT-B-16_SIE_OLP.pth` was trained with `SIE_VIEW` or `SIE_CAMERA`, check `"cv_embed" in sd` and set `SIE_CAMERA = ("cv_embed" in sd)` and `STRIDE_SIZE = [12, 12]` (verify positional embedding shape `sd["image_encoder.positional_embedding"].shape[0]`: `211` means stride `[12, 12]`, `129` means stride `[16, 16]`).
  - In `extract_transreid.py`:
    - `vit_base`: use `Repos/TransReID/configs/Market/vit_base.yml` (or `configs/MSMT17/vit_base.yml` with `num_class=751, camera_num=6`).
    - `vit_jpm_sie`: use `Repos/TransReID/configs/Market/vit_transreid_stride.yml` (`SIZE_TEST: [256, 128]`, `STRIDE_SIZE: [12, 12]`, `SIE_CAMERA: True`, `JPM: True`, `3840-D`). Check `sd["base.sie_embed"].shape[0]` (`6` for Market-1501) and pass that exact `camera_num`.
    - `vit_ssl_ics`: use `Repos/TransReID-SSL/transreid_pytorch/configs/market/vit_base_ics_384.yml` (`SIZE_TEST: [384, 128]`, `STRIDE_SIZE: [16, 16]`, `STEM_CONV: True`, `768-D`).

### 3.3 Exact Execution Sequence for Teammate A (Market-1501)
1. Run `detect_yolo_crops.py --sanity_test` then `detect_yolo_crops.py --max_per_group 50 --batch_size 16 --conf 0.15 --min_iou 0.20`.
2. Build topology: `python reid360/benchmark/saivt_topology.py`.
3. For each of the 8 Market-1501 models (`clipreid_vit_b_16`, `clipreid_vit_b_16_sie_olp`, `clipreid_rn50`, `osnet_ibn_x1_0`, `osnet_ain_x1_0`, `transreid_vit_base`, `transreid_vit_jpm_sie`, `transreid_ssl_vit_base_ics`):
   - Extract embeddings (`--batch_size 16 --num_class 751 --camera_num 6`) into `reid360/benchmark/embeddings/<model_id>`.
   - Run `eval_tracklets.py --emb_dir reid360/benchmark/embeddings/<model_id> --model_id <model_id>`.
   - Run `eval_topology.py --emb_dir reid360/benchmark/embeddings/<model_id> --model_id <model_id>`.
   - Run `generate_explainer.py --emb_dir reid360/benchmark/embeddings/<model_id> --out_png reid360/benchmark/<model_id>_artboard.png`.
4. Run `generate_topology_artboard.py` to generate `reid360/benchmark/topology_artboard.png`.
5. Write `reid360/BENCHMARK_REPORT.md` with the exact same sections (0 through 7) as the MSMT17 report.

---

## Part 4: Track-Specific Checkpoints & Commands for Teammate B (**DukeMTMC-reID Weights**)

> **Teammate B (`DukeMTMC-reID` Track)**: All models use `num_class = 702` and `camera_num = 8`.

### 4.1 Official DukeMTMC-reID Checkpoints to Download into `weights/`
Run this Python snippet to download and verify all 8 DukeMTMC-reID checkpoints via `gdown`:

```python
import os, gdown, torch

os.makedirs("weights", exist_ok=True)
DUKE_CKPTS = {
    # 1. CLIP-ReID (num_class=702, camera_num=8)
    "weights/Duke_clipreid_ViT-B-16.pth": "1ldjSkj-7pXAWmx8on5x0EftlCaolU4dY",
    "weights/Duke_clipreid_ViT-B-16_SIE_OLP.pth": "1zkHLrLy3z9lP0cR2MVQtr4ujoC6eQLKP",
    "weights/Duke_clipreid_RN50.pth": "1XXycuux__uDd9WKwaTAQ4W1RjLqnUphq",
    # 2. OSNet (512-D, DukeMTMC trained cross-domain checkpoints)
    "weights/osnet_ibn_x1_0_dukemtmc.pth": "1CNxL1IP0BjcE1TSttiVOID1VNipAjiF3",
    "weights/osnet_ain_x1_0_dukemtmc.pth": "1hypJvq8G04SOby6jvF337GEkg5K_bmCw",
    # 3. TransReID (num_class=702, camera_num=8)
    "weights/Duke_transreid_vit_base.pth": "17GQqFuTleAZWLD92AtEd1c_dnTyZHl4k",
    "weights/Duke_transreid_vit_jpm_sie.pth": "1BipxoqyThefQviJzuJIKtFJvNblIlPGN",
    # Note: damo-cv/TransReID-SSL did not publish a Duke fine-tuned checkpoint;
    # Download both TransReID DeiT-B (JPM+SIE) Duke AND LUPerson SSL pretrained ViT-B/16+ICS:
    "weights/Duke_transreid_deit_jpm_sie.pth": "1ltaX9zGFO31Wwwu47K9c4WTTBZVLdzLw",
    "weights/LUPerson_ssl_vit_base_ics.pth": "1ZFMCBZ-lNFMeBD5K8PtJYJfYEk5D9isd",
}

for dst, fid in DUKE_CKPTS.items():
    if not os.path.isfile(dst):
        print(f"Downloading {dst} ...")
        gdown.download(id=fid, output=dst, quiet=False)
    sd = torch.load(dst, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    print(f"[OK] {dst} ({os.path.getsize(dst)/(1024*1024):.2f} MB) | keys: {len(sd)}")
```

### 4.2 Config & Shape Notes for DukeMTMC-reID Checkpoints
- **Auto-detecting `camera_num` and `num_class` from checkpoint tensors**:
  - In `extract_clipreid.py`: inspect `sd["cv_embed"].shape[0]` (`8` for DukeMTMC) and `sd["classifier.weight"].shape[0]` (`702` for DukeMTMC). Even though DukeMTMC has 8 cameras (`0..7`), its outdoor campus cameras have no physical correspondence to SAIVT's 8 indoor cameras — so **still neutralize `model.cv_embed.data[:] = model.cv_embed.data.mean(dim=0, keepdim=True)`**.
  - In `extract_transreid.py`:
    - `vit_base`: use `Repos/TransReID/configs/DukeMTMC/vit_base.yml` (`num_class=702, camera_num=8`, `768-D`).
    - `vit_jpm_sie`: use `Repos/TransReID/configs/DukeMTMC/vit_transreid_stride.yml` (`num_class=702, camera_num=8`, `SIZE_TEST: [256, 128]`, `STRIDE_SIZE: [12, 12]`, `SIE_CAMERA: True`, `JPM: True`, `3840-D`), and neutralize `model.base.sie_embed` to its mean across the 8 Duke cameras.
    - **8th Model (`deit_jpm_sie` / `vit_ssl_ics`)**: Run `Duke_transreid_deit_jpm_sie.pth` (using `configs/DukeMTMC/vit_transreid_stride.yml` — DeiT-Base has the exact same architecture as ViT-Base in TransReID, `3840-D`), and optionally also run `LUPerson_ssl_vit_base_ics.pth` (`768-D`), documenting clearly that `damo-cv/TransReID-SSL` only released Market-1501 and MSMT17 supervised checkpoints.

### 4.3 Exact Execution Sequence for Teammate B (DukeMTMC-reID)
1. Run `detect_yolo_crops.py --sanity_test` then `detect_yolo_crops.py --max_per_group 50 --batch_size 16 --conf 0.15 --min_iou 0.20`.
2. Build topology: `python reid360/benchmark/saivt_topology.py`.
3. For each of the 8 DukeMTMC models:
   - Extract embeddings (`--batch_size 16 --num_class 702 --camera_num 8`) into `reid360/benchmark/embeddings/<model_id>`.
   - Run `eval_tracklets.py --emb_dir reid360/benchmark/embeddings/<model_id> --model_id <model_id>`.
   - Run `eval_topology.py --emb_dir reid360/benchmark/embeddings/<model_id> --model_id <model_id>`.
   - Run `generate_explainer.py --emb_dir reid360/benchmark/embeddings/<model_id> --out_png reid360/benchmark/<model_id>_artboard.png`.
4. Run `generate_topology_artboard.py` to generate `reid360/benchmark/topology_artboard.png`.
5. Write `reid360/BENCHMARK_REPORT.md` with the exact same sections (0 through 7) as the MSMT17 report.

---

## Part 5: Reference Code Snippets for Visual Barcodes, Artboards & Floorplan Rendering

> **For the Coding Agent**: Use these exact helper functions in `generate_explainer.py` and `generate_topology_artboard.py` so the visual artboards and interactive HTML look identical across all 3 team members' machines.

### 5.1 64-Dim Vector Fingerprint Barcode Helper (Pillow + Inline SVG)
```python
def vec_to_rgb_colors(vec, n_dims=64):
    """Map first n_dims of an L2-normalized embedding vector to Blue-White-Orange RGB tuples."""
    sub = vec[:n_dims].astype(np.float32)
    scale = max(float(np.percentile(np.abs(sub), 98)), 0.04)
    normed = np.clip(sub / scale, -1.0, 1.0)
    colors = []
    for v in normed:
        if v >= 0:
            r = int(round(235 + (245 - 235) * v))
            g = int(round(238 + (95 - 238) * v))
            b = int(round(245 + (45 - 245) * v))
        else:
            t = -v
            r = int(round(235 + (40 - 235) * t))
            g = int(round(238 + (120 - 238) * t))
            b = int(round(245 + (245 - 245) * t))
        colors.append((r, g, b))
    return colors

def draw_barcode_pil(draw, x, y, w, h, vec, n_dims=64):
    """Draw a 64-dim vector fingerprint barcode directly on a Pillow ImageDraw canvas."""
    colors = vec_to_rgb_colors(vec, n_dims=n_dims)
    step = w / n_dims
    for i, col in enumerate(colors):
        x1 = int(round(x + i * step))
        x2 = int(round(x + (i + 1) * step))
        draw.rectangle([x1, y, max(x1 + 1, x2), y + h], fill=col)

def make_barcode_svg(vec, n_dims=64, width=160, height=16):
    """Render an inline SVG barcode strip for the interactive HTML explainer."""
    colors = vec_to_rgb_colors(vec, n_dims=n_dims)
    w_bar = width / n_dims
    rects = [
        f'<rect x="{i * w_bar:.2f}" y="0" width="{w_bar + 0.3:.2f}" height="{height}" '
        f'fill="rgb({r},{g},{b})"><title>dim[{i}] = {vec[i]:+.4f}</title></rect>'
        for i, (r, g, b) in enumerate(colors)
    ]
    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" style="border-radius:3px;display:block;">'
        + "".join(rects) + "</svg>"
    )
```

### 5.2 Selecting the 3 Complementary Visual Cases per Model (`select_illustrative_cases`)
```python
def select_illustrative_cases(eval_data):
    """Pick 3 real query cases from per_query_top_k:
    Case 1: Clean Rank-1 Hit (prefer Subject 1 with >=3 positives)
    Case 2: Rank-5 Recovery (Rank-1 wrong, true match recovered at Rank 2..5)
    Case 3: Hard Look-Alike in Camera 4 (steep angle Rank-1 miss)
    """
    queries = eval_data["per_query_top_k"]
    s1_hits = [q for q in queries if q["subject_id"] == 1 and q["rank1_hit"] and q["num_positives"] >= 3]
    case1 = max(s1_hits or [q for q in queries if q["rank1_hit"]], key=lambda q: (q["ap"], q["num_positives"]))

    r5_cands = [q for q in queries if (not q["rank1_hit"]) and any(t["is_match"] for t in q["top_k"][1:5])]
    case2 = max(r5_cands, key=lambda q: (q["ap"], q["num_frames"]))

    used = {(case1["subject_id"], case1["camera_id"]), (case2["subject_id"], case2["camera_id"])}
    c4_misses = [q for q in queries if q["camera_id"] == 4 and (not q["rank1_hit"]) and (q["subject_id"], q["camera_id"]) not in used]
    case3 = max(c4_misses or [q for q in queries if not q["rank1_hit"]], key=lambda q: q["top_k"][0]["score"])

    cam4_r1 = eval_data["per_camera"].get("4", {}).get("rank1", 0.0)
    return [
        ("Case 1 — Clean Rank-1 Hit", "Why Rank-1 succeeds: distinctive outfit & steady tracklet pooling", case1),
        ("Case 2 — Rank-5 Recovery", "Why Rank-5 > Rank-1: #1 was a distractor, true person was #2-#5", case2),
        ("Case 3 — Hard Look-Alike (Camera 4)", f"Why Camera 4 is harder ({cam4_r1:.2f}% R1): steep angle + similar clothing", case3),
    ]
```
