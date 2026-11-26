# ReID-360: Topology-Aware Multi-Camera Person Re-Identification Benchmark Report (MSMT17 Track)

---

## 0. Project Objective & Purpose

### A. Core Objective of the FYP (`ReID-360`)
Our Final Year Project (**ReID-360: Topology-Aware Multi-Camera Person Re-Identification**) addresses a fundamental limitation of standard Person Re-Identification (Re-ID) systems:
- **Standard Re-ID searches blindly across the entire camera network (Global Search)**. When a person is seen in Camera $C$, a conventional system compares their embedding against **every** gallery tracklet from all other cameras ($C' \neq C$). In a real building or campus, this wastes compute on physically unreachable cameras and—even worse—allows **look-alike distractors** (people wearing similar dark/neutral clothing at the opposite end of the building) to outscore the true person, causing **Rank-1 false matches**.
- **Topology-Aware Re-ID uses the physical camera floorplan graph**. If we know which cameras physically connect to or overlap with Camera $C$ (its **1-hop neighbors**), the system can:
  1. **Next-Camera Handoff Search**: When tracking a person leaving Camera $C$, search **only** the physically reachable 1-hop neighbor cameras, pruning unreachable distractors and cutting gallery comparisons by more than half.
  2. **Tiered Search (1-Hop Neighbors First $\rightarrow$ Global Fallback)**: For general retrieval where the person's current zone is unknown, search 1-hop neighbor cameras first; if the top-1 neighbor match has cosine similarity $\ge \tau$, resolve the query immediately; otherwise, fall back to a global search across all remaining cameras.

### B. Purpose of This Benchmark & Team Split
Before building the final real-time tracking & UI pipeline, we conducted a controlled, end-to-end **cross-domain generalization benchmark** on the **SAIVT-SoftBio (`Uncontrolled`)** dataset (`152` subjects walking naturally across `8` indoor building cameras) using realistic **YOLO26l** person detections (`33,419` matched crops $\rightarrow$ `787` tracklets).

To evaluate how both **model architecture** and **source training dataset** affect unseen indoor multi-camera generalization, our 3-person team split the benchmark across 3 source training datasets while keeping every pipeline parameter identical (`batch_size = 16`, same `33,419` YOLO26l crops, same tracklet pooling, same Figure-3 camera topology):
1. **Track 1 (This Report — Completed)**: **MSMT17** pretrained weights (`15` cameras, `1,041` training IDs, `126,441` boxes).
2. **Track 2 (Teammate A)**: **Market-1501** pretrained weights (`6` cameras, `751` training IDs).
3. **Track 3 (Teammate B)**: **DukeMTMC-reID** pretrained weights (`8` cameras, `702` training IDs).

Across each track, we benchmark **8 models across 3 major Re-ID architecture families**:
- **CLIP-ReID** (Vision-Language prompt-tuned Re-ID):
  1. `clipreid_vit_b_16` — ViT-B/16 baseline (`1280-D` concat of `768-D` BNNeck + `512-D` CLIP projection, `256×128`, stride `16×16`)
  2. `clipreid_vit_b_16_sie_olp` — ViT-B/16 + Side Information Embeddings (`SIE`) + Overlapping Patches (`OLP`, stride `12×12`, `1280-D`)
  3. `clipreid_rn50` — ResNet-50 CNN-CLIP-ReID (`3072-D` concat of `2048-D` BNNeck + `1024-D` attention pool, `256×128`)
- **OSNet** (Lightweight Omni-Scale CNN designed for fast multi-scale & cross-domain Re-ID):
  4. `osnet_ibn_x1_0` — OSNet with hand-crafted Instance-Batch Normalization (`512-D`, `256×128`, `2.17M` visual params)
  5. `osnet_ain_x1_0` — OSNet with Differentiable Architecture & Instance-Norm Search (`512-D`, `256×128`, `2.17M` visual params)
- **TransReID** (Pure Vision Transformer Re-ID):
  6. `transreid_vit_base` — ViT-B/16 baseline without SIE or JPM (`768-D`, `256×128`, stride `16×16`)
  7. `transreid_vit_jpm_sie` — ViT-B/16 + Jigsaw Patch Module (`JPM`) + `SIE` (`3840-D` concat of `768-D` global + `4 × 768-D` local stripe branches, `256×128`, stride `12×12`)
  8. `transreid_ssl_vit_base_ics` — Self-Supervised Pretrained on **LUPerson** (`4.18M` unlabeled person images) + **IBN Convolution Stem (`ICS`)** + MSMT17 supervised fine-tuning (`768-D`, `384×128`, stride `16×16`)

---

## 1. Hardware & Software Environment
| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4,096 MiB` VRAM) |
| **PyTorch / CUDA** | `2.4.1+cu121` (`torch.cuda.is_available() == True`, FP32 inference) |
| **Detector Library** | `ultralytics 8.4.216` (`weights/yolo26l.pt`) |
| **Package Manager** | `uv 0.13.9` |
| **Fixed Batch Size** | `batch_size = 16` across detector and all 8 feature extractors (ensures thermal stability on 4 GB laptop GPU and 100% fair FPS / VRAM comparison) |

---

## 2. Benchmark Protocol & Methodology
- **Dataset**: `Datasets/SAIVT-SoftBio/Uncontrolled` (Bialkowski et al., DICTA 2012) — **152 unique subjects** (1-to-1 identity mapping across folders `Subject001..Subject152`), **8 indoor surveillance cameras** (`Camera01..Camera08`), `64,472` total XML-annotated frames across `1,216` `(subject, camera)` groups (`788` non-empty tracklets; median tracklet length = `41` frames, mean = `53.0`, max = `242`).
- **Frame Sampling Cap (`50` frames/tracklet)**: Up to **50 evenly spaced frames** per `(subject_id, camera_id)` tracklet (`idx = np.linspace(0, n - 1, 50, dtype=int)`), yielding **`34,109` target frames** (`52.9%` of all dataset frames). Over half of all tracklets keep 100% of their frames; longer walks are evenly subsampled from entry to exit.
- **Realistic Person Detection (`Option A — YOLO26l`)**:
  - Run **YOLO26l** (`weights/yolo26l.pt`, `classes=[0]`, `imgsz=640`, `conf=0.15`, `min_iou=0.20`, FP32, `batch_size=16`) on the full `704×576` camera frames.
  - **Multi-Person Disambiguation**: Because SAIVT-SoftBio `Uncontrolled` captures crowded foyers and corridors (`22,038` of `34,109` sampled frames contain 2–6 people), when YOLO detects multiple people in a frame, we select the detection with the **highest IoU ($\ge 0.20$)** against that frame's ground-truth `*ROI.xml` bounding box. This guarantees we evaluate real YOLO detector crops (tighter and occasionally partially clipped compared to padded manual XML boxes) while never accidentally cropping a background bystander.
- **Handling `SIE_CAMERA=True` on Unseen Target Cameras**:
  - Models trained with Side Information Embeddings (`clipreid_vit_b_16_sie_olp` and `transreid_vit_jpm_sie`) learn a lookup table of `15` camera embeddings (`0..14`) for MSMT17's 15 cameras.
  - Because MSMT17 camera IDs have no physical correspondence to SAIVT's 8 indoor cameras, passing an arbitrary index (e.g., `cam_id=0`) would inject single-camera training bias. Instead, at load time we replace the SIE camera embedding table with its **mean vector across all 15 training cameras** (`sie_embed.data[:] = sie_embed.data.mean(dim=0, keepdim=True)`) and pass `cam_label = 0`. This preserves the exact activation magnitude expected by the Transformer layers while remaining completely neutral across unseen cameras.
- **Tracklet Embedding Pooling**:
  1. Extract one $D$-dimensional feature vector per detected person crop.
  2. **L2-normalize** each individual frame embedding (`||v_frame||_2 = 1.0`).
  3. **Mean-pool** all frame vectors belonging to the same `(subject_id, camera_id)` tracklet.
  4. **L2-normalize** the pooled tracklet vector (`||v_tracklet||_2 = 1.0`).
- **Cross-Camera Evaluation Protocol**:
  - Since each `(subject_id, camera_id)` forms a single pooled tracklet, evaluating cross-camera (`C' != C`) automatically excludes same-camera matches and tests whether the system can re-identify a person across different viewpoints and lighting zones.
  - Out of `787` detected tracklets (`152` subjects), **`786` are valid queries** (`1` tracklet — Subject `22` in Camera `4` — is excluded from queries because Subject `22` only ever appears in Camera `4` and has zero ground-truth matches in `C' != 4`; it remains in the gallery as a distractor for other queries).
  - Ranked by cosine similarity (`S = E @ E.T`); metrics computed: **Rank-1, Rank-5, Rank-10, mAP**, and per-camera breakdown (`Cam 1..8`).
- **Compute & Speed Profiling**:
  - Perform 1 CUDA warmup forward pass (`batch_size=16`), call `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats(0)`.
  - Time **Pure GPU Inference Time (s)** with `torch.cuda.synchronize()` immediately before host-to-device copy/forward and after forward (excluding disk I/O), plus **Total Wall Time (s)**, **ms/image**, **FPS**, **Peak VRAM Allocated & Reserved (MB)**, **Visual & Total Parameters (M)**, and **Checkpoint File Size (MB)**.

---

## 3. Checkpoint 1 — YOLO26l 10-Frame GPU Sanity Test
- **Script**: [`reid360/benchmark/detect_yolo_crops.py`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/detect_yolo_crops.py)
- **Visual Verification Grid**: [`reid360/benchmark/sanity_yolo26l.jpg`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/sanity_yolo26l.jpg)
- **Settings**: `weights/yolo26l.pt` (`26.30 M` params, `50.75 MB`), `batch_size=16`, `imgsz=640`, `conf=0.25`, `min_iou=0.30`.

| Metric | Sanity Test Result (10 frames across Cams 1–8) |
| :--- | :---: |
| **Matched / Total Frames** | `9 / 10` (`90.0%`) |
| **Multi-Person Frames Disambiguated** | `7 / 7` (`100%` target person picked, bystanders ignored) |
| **Avg IoU (tight YOLO vs padded XML ROI)** | `0.4692` |
| **Avg Detection Confidence** | `0.8639` |
| **Pure GPU Inference Time** | `0.341 s` (`34.12 ms/img`, `29.31 FPS`) |
| **Total Wall Time** | `0.457 s` (`21.90 FPS`) |
| **Peak VRAM Allocated / Reserved** | `1,013.05 MB` / `1,576.00 MB` |

**Observations from [`sanity_yolo26l.jpg`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/sanity_yolo26l.jpg):**
1. **Multi-person disambiguation works cleanly**: On `Subject001/Camera03` (3 sampled frames with 5–6 people) and other crowded cameras, IoU matching picked the exact target subject and ignored all bystanders.
2. **Tighter crops than XML**: SAIVT's ground-truth XML boxes include generous background padding, while YOLO26l produces much tighter boxes around the person. Because of that padding difference, even well-centered YOLO boxes score `IoU ≈ 0.39–0.53` against XML.
3. **1 missed frame (`S025 C5 F1530`)**: Subject wearing dark clothing against a dark floor/wall was missed at `conf=0.25`, motivating `conf=0.15, min_iou=0.20` for the full run.

---

## 4. Checkpoint 2 — Full-Dataset YOLO26l Detection (`Cap = 50`)
- **Command**: `.\.venv\Scripts\python.exe reid360\benchmark\detect_yolo_crops.py --max_per_group 50 --batch_size 16 --conf 0.15 --min_iou 0.20`
- **Outputs**: [`reid360/benchmark/yolo26l_stats.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/yolo26l_stats.json), [`reid360/benchmark/yolo26l_detections.csv`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/yolo26l_detections.csv), crops saved to `reid360/benchmark/yolo26l_crops/` (`33,419` JPEG files).

| Detector | Target Frames | Matched Frames | Missed Frames | Detection Rate | Multi-Person Disambiguated | Avg IoU | Avg Conf | Pure GPU Time (s) | Wall Time (s) | ms / img (Infer) | FPS (Infer / Wall) | Peak VRAM Alloc / Res (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo26l.pt` | `34,109` | `33,419` | `690` | `97.98%` | `21,941 / 22,038` (`99.56%`) | `0.5062` | `0.8432` | `847.672` | `1,076.827` | `24.85` | `40.24 / 31.68` | `1,483.31 / 2,296.00` |

**Coverage Verification:**
- **Subjects covered**: `152 / 152` (`100%`)
- **Tracklets (`(subject, camera)`) covered**: `787 / 788` (`99.87%`)
- **Zero-match tracklets**: Only `1` tracklet — `(Subject 39, Camera 6)`, which had only `1` annotated frame (`frame 3396`) and was missed (`IoU = 0.0`).
- **Original folders**: `Datasets/SAIVT-SoftBio/` and `crops/` (`21,928` files) remain untouched.

---

## 5. Checkpoints 3 & 4 — Blind Global Cross-Camera Benchmark (MSMT17 Weights, All 8 Models)

### A. Overall Accuracy + Compute + Speed Leaderboard (`batch_size = 16`, `33,419` YOLO26l crops → `787` tracklets, `786` valid queries)
| Rank | Family | Variant | Weights | Input Size | Emb Dim | Batch | Params (M) | Ckpt (MB) | Pure GPU Time (s) | ms / img | FPS | Peak VRAM Alloc / Res (MB) | Rank-1 | Rank-5 | Rank-10 | mAP |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **TransReID** | **`SSL (ViT-B/16+ICS)`** | `MSMT17_transreid_ssl_vit_base_ics.pth` | `384×128` | **`768-D`** | `16` | `88.44` *(90.01 total)* | `343.42` | `381.575` | `11.418` | `87.58` | `522.76 / 676.00` | **`86.77%`** | **`96.69%`** | **`98.35%`** | **`71.95%`** |
| **2** | **CLIP-ReID** | `ViT-B-16 (SIE+OLP)` | `MSMT17_clipreid_ViT-B-16_SIE_OLP.pth` | `256×128` | `1280-D` | `16` | `86.22` *(127.81 total)* | `487.85` | `408.007` | `12.209` | `81.91` | `664.15 / 1,088.00` | `80.66%` | `92.88%` | `95.29%` | `61.95%` |
| **3** | **CLIP-ReID** | `ViT-B-16` | `MSMT17_clipreid_ViT-B-16_60.pth` | `256×128` | `1280-D` | `16` | `86.14` *(127.74 total)* | `487.57` | `240.882` | `7.208` | `138.74` | `601.44 / 1,048.00` | `79.90%` | `93.89%` | `97.58%` | `61.54%` |
| **4** | **TransReID** | `ViT-B (no SIE/JPM)` | `MSMT17_transreid_vit_base.pth` | `256×128` | `768-D` | `16` | `85.75` *(87.32 total)* | `333.15` | `227.843` | `6.818` | `146.68` | `425.83 / 528.00` | `79.01%` | `93.13%` | `95.29%` | `57.47%` |
| **5** | **TransReID** | `ViT-B (JPM+SIE)` | `MSMT17_transreid_vit_jpm_sie.pth` | `256×128` | `3840-D` | `16` | `100.01` *(104.77 total)* | `399.79` | `416.731` | `12.470` | `80.19` | `530.04 / 682.00` | `77.48%` | `92.11%` | `95.42%` | `56.98%` |
| **6** | **OSNet** | **`osnet_ain_x1_0`** | `osnet_ain_x1_0_msmt17.pth` | `256×128` | **`512-D`** | `16` | **`2.17`** *(4.29 total)* | `16.49` | **`66.735`** | **`1.997`** | **`500.77`** | **`184.66 / 260.00`** | `72.14%` | `87.79%` | `91.86%` | `47.64%` |
| **7** | **OSNet** | `osnet_ibn_x1_0` | `osnet_ibn_x1_0_msmt17.pth` | `256×128` | `512-D` | `16` | **`2.17`** *(4.30 total)* | **`16.48`** | `69.826` | `2.089` | `478.60` | `208.74 / 262.00` | `67.56%` | `85.75%` | `91.35%` | `46.48%` |
| **8** | **CLIP-ReID** | `RN50` | `MSMT17_clipreid_RN50.pth` | `256×128` | `3072-D` | `16` | `38.48` *(82.21 total)* | `314.16` | `122.124` | `3.654` | `273.65` | `468.29 / 644.00` | `63.99%` | `83.46%` | `89.31%` | `39.61%` |

### B. Per-Camera Breakdown (`Cam 1` to `Cam 8`) & Visual Artifacts
- **Evaluation Script**: [`reid360/benchmark/eval_tracklets.py`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/eval_tracklets.py)
- **Valid Queries**: `786 / 787` tracklets (`1` excluded: Subject `22` in Camera `4`, which has no cross-camera match).
- **UI-Ready & Visual Artifacts**:
  - Central Leaderboard: [`reid360/benchmark/results_leaderboard.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/results_leaderboard.json)
  - Interactive Multi-Model Explainer HTML: [`reid360/benchmark/visual_explainer.html`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/visual_explainer.html) *(Compare tab + Topology tab + 8 per-model tabs)*
  - PNG Artboards:
    - CLIP-ReID: [`clipreid_vit_b_16_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/clipreid_vit_b_16_artboard.png) | [`clipreid_vit_b_16_sie_olp_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/clipreid_vit_b_16_sie_olp_artboard.png) | [`clipreid_rn50_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/clipreid_rn50_artboard.png)
    - OSNet: [`osnet_ibn_x1_0_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/osnet_ibn_x1_0_artboard.png) | [`osnet_ain_x1_0_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/osnet_ain_x1_0_artboard.png)
    - TransReID: [`transreid_vit_base_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/transreid_vit_base_artboard.png) | [`transreid_vit_jpm_sie_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/transreid_vit_jpm_sie_artboard.png) | [`transreid_ssl_vit_base_ics_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/transreid_ssl_vit_base_ics_artboard.png)
  - Detailed Model JSONs:
    - [`clipreid_vit_b_16/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/clipreid_vit_b_16/eval_results.json) | [`clipreid_vit_b_16_sie_olp/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/clipreid_vit_b_16_sie_olp/eval_results.json) | [`clipreid_rn50/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/clipreid_rn50/eval_results.json)
    - [`osnet_ibn_x1_0/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/osnet_ibn_x1_0/eval_results.json) | [`osnet_ain_x1_0/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/osnet_ain_x1_0/eval_results.json)
    - [`transreid_vit_base/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/transreid_vit_base/eval_results.json) | [`transreid_vit_jpm_sie/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/transreid_vit_jpm_sie/eval_results.json) | [`transreid_ssl_vit_base_ics/eval_results.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/embeddings/transreid_ssl_vit_base_ics/eval_results.json)

| Camera | Physical Zone | Queries | `TransReID-SSL (ICS)` R1 / mAP | `CLIP-ReID ViT (SIE+OLP)` R1 / mAP | `CLIP-ReID ViT-B-16` R1 / mAP | `TransReID ViT-B` R1 / mAP | `TransReID (JPM+SIE)` R1 / mAP | `OSNet AIN-x1.0` R1 / mAP | `OSNet IBN-x1.0` R1 / mAP | `CLIP-ReID RN50` R1 / mAP |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cam 1** | Left Foyer (Upper) | `118` | **`81.36%` / `71.10%`** | `73.73%` / `61.33%` | `72.88%` / `59.81%` | `73.73%` / `56.45%` | `67.80%` / `56.29%` | `61.86%` / `45.42%` | `61.86%` / `43.60%` | `54.24%` / `37.84%` |
| **Cam 2** | Center Lounge (South) | `29` | **`72.41%` / `57.47%`** | `62.07%` / `43.15%` | **`72.41%`** / `46.69%` | `58.62%` / `37.30%` | `55.17%` / `38.32%` | `55.17%` / `31.31%` | `55.17%` / `29.17%` | `51.72%` / `26.15%` |
| **Cam 3** | Right Foyer | `116` | **`89.66%` / `67.35%`** | `78.45%` / `55.22%` | `79.31%` / `55.28%` | `77.59%` / `49.71%` | `76.72%` / `48.59%` | `70.69%` / `42.50%` | `62.07%` / `40.28%` | `62.93%` / `37.22%` |
| **Cam 4** | East Entrance Door | `99` *(1 excl.)* | **`70.71%` / `58.33%`** | `64.65%` / `48.02%` | `64.65%` / `49.88%` | `65.66%` / `40.22%` | `54.55%` / `37.84%` | `46.46%` / `23.86%` | `41.41%` / `25.57%` | `41.41%` / `19.36%` |
| **Cam 5** | North Entrance Lobby | `125` | **`90.40%` / `77.31%`** | `83.20%` / `66.94%` | `83.20%` / `66.73%` | `78.40%` / `65.87%` | `80.00%` / `63.25%` | `74.40%` / `52.05%` | `68.80%` / `50.78%` | `68.00%` / `41.48%` |
| **Cam 6** | Left Foyer (Lower) | `76` | **`85.53%` / `68.46%`** | `82.89%` / `56.79%` | `76.32%` / `54.79%` | `81.58%` / `56.51%` | **`85.53%`** / `57.92%` | `68.42%` / `41.60%` | `65.79%` / `41.40%` | `52.63%` / `32.51%` |
| **Cam 7** | West Entrance Door | `109` | **`96.33%` / `87.01%`** | `94.50%` / `78.42%` | `92.66%` / `77.97%` | `93.58%` / `75.30%` | `94.50%` / `76.45%` | `92.66%` / `70.09%` | `88.99%` / `68.61%` | `84.40%` / `57.40%` |
| **Cam 8** | Central Corridor | `114` | **`94.74%` / `75.11%`** | `91.23%` / `68.57%` | `89.47%` / `66.72%` | `87.72%` / `60.94%` | `89.47%` / `61.52%` | `91.23%` / `57.70%` | `84.21%` / `55.85%` | `81.58%` / `50.54%` |
| **Overall** | **All 8 Cameras** | **`786`** | **`86.77%` / `71.95%`** | `80.66%` / `61.95%` | `79.90%` / `61.54%` | `79.01%` / `57.47%` | `77.48%` / `56.98%` | `72.14%` / `47.64%` | `67.56%` / `46.48%` | `63.99%` / `39.61%` |

### C. Key Architectural Takeaways (Global Search)
1. **Undisputed Accuracy Champion — `TransReID-SSL (ViT-B/16+ICS)` (`86.77%` Rank-1, `71.95%` mAP)**:
   - Self-supervised DINO pretraining on **LUPerson** (`4.18M` unlabeled person images) + replacing ViT's single patch-projection layer with an **IBN Convolution Stem (`ICS`)** + `384×128` resolution + MSMT17 fine-tuning outperforms the second-best model (`CLIP-ReID ViT-B-16 SIE+OLP`) by **`+6.11%` Rank-1 and `+10.00%` mAP**, while outputting compact **`768-D`** embeddings (`1.67×` smaller than CLIP-ReID's `1280-D` and `5×` smaller than `TransReID JPM+SIE`'s `3840-D`) and using less VRAM (`522.76 MB`).
   - It wins on **every single camera (`Cam 1` through `Cam 8`)**, including a massive jump on the hardest camera, **Camera 4** (`70.71%` Rank-1 / `58.33%` mAP vs `64.65%` / `49.88%` for CLIP-ReID).
2. **Runner-Up Family — `CLIP-ReID ViT-B-16 (SIE+OLP)` (`80.66%` Rank-1, `61.95%` mAP) & `ViT-B-16` (`79.90%` Rank-1, `61.54%` mAP)**:
   - CLIP's multimodal pretraining provides strong clothing/attribute semantics. Adding overlapping `12×12` patches (`OLP`) and camera-neutralized `SIE` adds `+0.76%` Rank-1 and `+0.41%` mAP globally (and `+3.15%` Rank-1 on Next-Camera Handoffs), at the cost of `1.69×` slower inference (`81.91 FPS` vs `138.74 FPS`).
3. **Why `TransReID ViT-B (no SIE/JPM)` (`79.01%` R1, `146.68 FPS`) Edges Out `TransReID (JPM+SIE)` (`77.48%` R1, `80.19 FPS`) in Blind Global Search, But Loses in Local Handoff**:
   - `TransReID (JPM+SIE)` concatenates `1` global `768-D` branch + `4` local horizontal-stripe `768-D` branches (`3840-D` total). In steep overhead views like **Camera 4** (`54.55%` vs `65.66%` R1), perspective foreshortening shifts body parts across the rigid horizontal stripes. However, when matching across adjacent cameras with similar elevation (**Next-Camera Handoff**), `JPM+SIE` outperforms `ViT-B` (**`51.97%` vs `49.61%` Rank-1**, rescuing `46` transitions vs `39`).
4. **Best Lightweight / Real-Time Edge Model — `OSNet AIN-x1.0` (`500.77 FPS`, `72.14%` Rank-1)**:
   - With only **`2.17M` visual parameters** (`16.49 MB` checkpoint, `184.66 MB` VRAM), `osnet_ain_x1_0` runs **`3.6×` to `6.1×` faster** than the ViT models, beats `osnet_ibn_x1_0` by **`+4.58%` Rank-1** (`72.14%` vs `67.56%`), and beats the `38.48M`-parameter `CLIP-ReID RN50` (`63.99%` Rank-1) by **`+8.15%` Rank-1 and `+8.03%` mAP** while running **`1.83×` faster**.

---

## 6. SAIVT-SoftBio Camera Topology & Topology-Aware Search

- **Scripts**: [`reid360/benchmark/saivt_topology.py`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/saivt_topology.py) | [`reid360/benchmark/eval_topology.py`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/eval_topology.py) | [`reid360/benchmark/generate_topology_artboard.py`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/generate_topology_artboard.py)
- **Visuals & JSON**: [`reid360/benchmark/topology_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/topology_artboard.png) | [`reid360/benchmark/visual_explainer.html`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/visual_explainer.html) *(Topology-Aware Search tab)* | [`reid360/benchmark/saivt_topology.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/saivt_topology.json) | [`reid360/benchmark/topology_leaderboard.json`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/topology_leaderboard.json)

### A. How the Camera Topology Was Derived (Bialkowski et al. 2012, Figure 3)
We derived the physical camera topology directly from **Figure 3** (*"Plan view of the camera setup showing the approximate field of view of each camera and the 3 main entrances to the building"*, page 3 of `Datasets/SAIVT-SoftBio/Bialkowski2012.pdf`) and cross-checked every edge against the ground-truth XML frame timestamps (`frame_start..frame_end`) across all `152` subjects.

#### Physical Layout of the 8 Building Cameras & 3 Entrances
The building floorplan consists of three connected indoor zones with three external entrances (**West Entrance**, **North Entrance**, and **East Entrance**) and an **Elevator bank** in the southwest corner:
1. **West / Left Foyer Zone (`C7`, `C6`, `C1`)**:
   - **Camera 7 (`West Entrance Door`)** sits at the West Entrance looking east across the left foyer.
   - **Camera 6 (`Left Foyer Lower`)** sits near the southern elevators looking north-east across the left foyer.
   - **Camera 1 (`Left Foyer Upper`)** sits on the north wall of the left foyer looking south-east toward the central lobby.
   - Because `C1`, `C6`, and `C7` have heavily overlapping fields of view in the left foyer, they form a triangle (`C1 ↔ C6`, `C1 ↔ C7`, `C6 ↔ C7`), and both `C1` and `C7` connect directly eastward into the North Entrance Lobby (`C5`).
2. **Central Lobby & Corridor Zone (`C5`, `C8`, `C2`)**:
   - **Camera 5 (`North Entrance Lobby`)** sits at the North Entrance looking south-east across the central lobby, bridging the West Foyer (`C1`, `C7`) with the Central Corridor (`C8`) and Center Lounge (`C2`).
   - **Camera 8 (`Central Corridor`)** sits in the middle corridor looking west toward `C5` and `C2`, while pedestrians walking east pass directly from `C8` into the Right Foyer (`C3`).
   - **Camera 2 (`Center Lounge South`)** sits on the south wall looking north-east, connecting `C5`, `C8`, and `C3`.
3. **East / Right Foyer Zone (`C3`, `C4`)**:
   - **Camera 3 (`Right Foyer`)** sits on the north wall of the right foyer looking south-east toward the East Entrance (`C4`) and connects westward to `C8` and `C2`.
   - **Camera 4 (`East Entrance Door`)** sits at the far East Entrance looking south-west into the right foyer. **Physically, anyone entering or leaving Camera 4 must pass through Camera 3 (`C4 ↔ C3` is its only 1-hop connection)**.

#### Complete 1-Hop Physical Adjacency Table & Dataset Validation
| Camera | Building Zone / Location | 1-Hop Neighbor Cameras | Physical Transition Paths & Observed Consecutive Transitions (`625 / 636` total) | Gallery Tracklets in 1-Hop Neighbors (vs Global `C' != C`) | Search Space Pruned by 1-Hop |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **Cam 1** | Left Foyer (Upper) | **`[5, 6, 7]`** | `C1↔C7` (`101` transitions, `108` FOV overlaps), `C1↔C5` (`51` trans, `22` overlaps), `C1↔C6` (`40` trans, `24` overlaps) | `310` vs `669` | **`-53.66%`** |
| **Cam 2** | Center Lounge (South) | **`[3, 5, 8]`** | `C2↔C3` (`15` trans, `6` overlaps), `C2↔C8` (`14` trans, `8` overlaps), `C2↔C5` (`9` trans, `6` overlaps) | `355` vs `758` | **`-53.17%`** |
| **Cam 3** | Right Foyer | **`[2, 4, 8]`** | `C3↔C8` (`101` trans, `1` overlap), `C3↔C4` (`99` trans, `75` overlaps), `C3↔C2` (`15` trans, `6` overlaps) | `243` vs `671` | **`-63.79%`** |
| **Cam 4** | East Entrance Door | **`[3]`** | `C4↔C3` (`99` trans, `75` overlaps) — single physical bottleneck at East Entrance | **`116` vs `687`** | **`-83.11%`** |
| **Cam 5** | North Entrance Lobby | **`[1, 2, 7, 8]`** | `C5↔C8` (`100` trans, `22` overlaps), `C5↔C7` (`52` trans, `34` overlaps), `C5↔C1` (`51` trans, `22` overlaps), `C5↔C2` (`9` trans, `6` overlaps) | `370` vs `662` | **`-44.11%`** |
| **Cam 6** | Left Foyer (Lower) | **`[1, 7]`** | `C6↔C7` (`43` trans, `49` overlaps), `C6↔C1` (`40` trans, `24` overlaps) | `227` vs `711` | **`-68.07%`** |
| **Cam 7** | West Entrance Door | **`[1, 5, 6]`** | `C7↔C1` (`101` trans, `108` overlaps), `C7↔C5` (`52` trans, `34` overlaps), `C7↔C6` (`43` trans, `49` overlaps) | `319` vs `678` | **`-52.95%`** |
| **Cam 8** | Central Corridor | **`[2, 3, 5]`** | `C8↔C3` (`101` trans, `1` overlap), `C8↔C5` (`100` trans, `22` overlaps), `C8↔C2` (`14` trans, `8` overlaps) | `270` vs `673` | **`-59.88%`** |

- **Empirical Validation on Real Pedestrian Trajectories**:
  - By sorting each subject's camera appearances by their median frame timestamp, we extracted all **`636` consecutive camera transitions** across the `152` subjects (`635` valid transitions among the `787` YOLO26l-detected tracklets).
  - **`625 / 636` (`98.27%`)** of all consecutive transitions in the dataset follow an exact 1-hop edge in `ADJACENCY_1HOP`!
  - The remaining `11` transitions (`1.73%`, e.g., `C1 ↔ C2` or `C8 ↔ C1`) are **2-hop transitions** where a subject walked past the edge of `C5` without being annotated in `C5`.

---

### B. Mode A — Next-Camera Handoff (`635` Valid Transitions): Blind Global vs Topology 1-Hop
When a subject transitions from Camera $C_{\text{from}} \rightarrow C_{\text{to}}$, **Blind Global Search** ranks all tracklets across all `7` other cameras (`673.7` average candidates), whereas **Topology 1-Hop Search** ranks only tracklets in `ADJACENCY_1HOP[C_from]` (`286.2` average candidates — a **`-57.52%` search space reduction**):

| Model | Search Mode | Avg Candidates | Search Space Saved | Query Latency | Rank-1 | Rank-5 | Rank-10 | MRR | Transitions Rescued (Global Fail → Topo Rank-1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TransReID `SSL (ViT-B/16+ICS)`** | Blind Global | `673.7` | `—` | `98.21 µs/q` | `58.74%` | `78.74%` | `84.57%` | `67.81%` | — |
| **TransReID `SSL (ViT-B/16+ICS)`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | `102.70 µs/q` | **`68.35%` (`+9.61%`)** | **`87.40%` (`+8.66%`)** | **`94.33%` (`+9.76%`)** | **`77.26%` (`+9.45%`)** | **`59` rescues** |
| **CLIP-ReID `ViT-B-16 (SIE+OLP)`** | Blind Global | `673.7` | `—` | `117.30 µs/q` | `50.08%` | `69.13%` | `78.27%` | `59.13%` | — |
| **CLIP-ReID `ViT-B-16 (SIE+OLP)`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`97.49 µs/q` (`1.20×`)** | **`57.95%` (`+7.87%`)** | **`78.43%` (`+9.30%`)** | **`87.56%` (`+9.29%`)** | **`67.71%` (`+8.58%`)** | **`49` rescues** |
| **CLIP-ReID `ViT-B-16`** | Blind Global | `673.7` | `—` | `87.56 µs/q` | `47.87%` | `69.13%` | `76.85%` | `57.33%` | — |
| **CLIP-ReID `ViT-B-16`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`73.79 µs/q` (`1.19×`)** | **`54.80%` (`+6.93%`)** | **`79.84%` (`+10.71%`)** | **`88.19%` (`+11.34%`)** | **`65.88%` (`+8.55%`)** | **`44` rescues** |
| **TransReID `ViT-B (JPM+SIE)`** | Blind Global | `673.7` | `—` | `475.11 µs/q` | `44.57%` | `65.67%` | `74.17%` | `54.45%` | — |
| **TransReID `ViT-B (JPM+SIE)`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`146.50 µs/q` (`3.24×`)** | **`51.97%` (`+7.40%`)** | **`77.32%` (`+11.65%`)** | **`85.67%` (`+11.50%`)** | **`63.46%` (`+9.01%`)** | **`46` rescues** |
| **TransReID `ViT-B (no SIE/JPM)`** | Blind Global | `673.7` | `—` | `77.18 µs/q` | `43.46%` | `65.83%` | `72.60%` | `53.38%` | — |
| **TransReID `ViT-B (no SIE/JPM)`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | `95.62 µs/q` | **`49.61%` (`+6.15%`)** | **`77.01%` (`+11.18%`)** | **`85.04%` (`+12.44%`)** | **`62.19%` (`+8.81%`)** | **`39` rescues** |
| **OSNet `osnet_ain_x1_0`** | Blind Global | `673.7` | `—` | `72.74 µs/q` | `37.48%` | `55.91%` | `63.62%` | `46.19%` | — |
| **OSNet `osnet_ain_x1_0`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`68.68 µs/q` (`1.06×`)** | **`44.41%` (`+6.93%`)** | **`66.93%` (`+11.02%`)** | **`74.80%` (`+11.18%`)** | **`54.86%` (`+8.67%`)** | **`43` rescues** |
| **OSNet `osnet_ibn_x1_0`** | Blind Global | `673.7` | `—` | `73.27 µs/q` | `37.32%` | `54.49%` | `61.10%` | `45.56%` | — |
| **OSNet `osnet_ibn_x1_0`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`69.46 µs/q` (`1.05×`)** | **`44.41%` (`+7.09%`)** | **`65.98%` (`+11.49%`)** | **`74.33%` (`+13.23%`)** | **`54.40%` (`+8.84%`)** | **`44` rescues** |
| **CLIP-ReID `RN50`** | Blind Global | `673.7` | `—` | `416.70 µs/q` | `31.18%` | `47.09%` | `55.12%` | `39.30%` | — |
| **CLIP-ReID `RN50`** | **Topology 1-Hop** | **`286.2`** | **`-57.52%`** | **`174.28 µs/q` (`2.39×`)** | **`36.85%` (`+5.67%`)** | **`58.90%` (`+11.81%`)** | **`67.72%` (`+12.60%`)** | **`47.50%` (`+8.20%`)** | **`36` rescues** |

**Concrete "Topology Rescue" Examples (Visualized in [`topology_artboard.png`](file:///d:/Abdullah%20Files/Programmming/FYP/reid360/benchmark/topology_artboard.png)):**
1. **`TransReID-SSL (ViT-B/16+ICS)` — Subject 072 (`Camera 4 → Camera 3`)**:
   - **Blind Global Search** compared against `686` tracklets across all 7 other cameras and returned **Wrong Subject 094 in Camera 5** (`sim = 0.8989`), pushing the true Subject 072 in Camera 3 (`sim = 0.7846`) down to **Rank #45**!
   - **Topology 1-Hop Search** knows Camera 4 only connects to Camera 3 (`116` tracklets, **`-83.1%` search space**), pruning the unreachable Camera 5 distractor and locking onto **True Subject 072 in Camera 3 at Rank #1**.
2. **`CLIP-ReID ViT-B-16` — Subject 109 (`Camera 4 → Camera 3`)**:
   - **Blind Global Search** searched `682` tracklets and picked **Wrong Subject 122 in Camera 5** (`sim = 0.9152`), pushing the true Subject 109 in Camera 3 (`sim = 0.8901`) to **Rank #12**.
   - **Topology 1-Hop Search** searched only Camera 3's `116` tracklets (`-83.0%` search space) and recovered **True Subject 109 at Rank #1**.

---

### C. Mode B — Tiered Search (1-Hop Neighbors First → Global Fallback if Similarity `< τ`)
Evaluated across all `786` valid cross-camera tracklet queries (each model evaluated at its recommended cosine similarity threshold `τ`):

| Model | Mode / Threshold | Queries Resolved Locally (1-Hop) | Avg Candidates Searched | Search Space Saved | Rank-1 | Rank-5 | Rank-10 | mAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TransReID `SSL (ViT-B/16+ICS)`** | Blind Global Baseline | `0%` | `679.6` | `—` | `86.77%` | `96.69%` | `98.35%` | `71.95%` |
| **TransReID `SSL (ViT-B/16+ICS)`** | **Tiered (`τ = 0.94`)** | `45.04%` | `509.6` | **`-25.02%`** | **`87.15%` (`+0.38%`)** | **`96.69%`** | **`98.35%`** | `71.92%` |
| **TransReID `SSL (ViT-B/16+ICS)`** | **Tiered (`τ = 0.90`)** | **`80.03%`** | **`370.0`** | **`-45.56%`** | **`86.77%` (`0.00%`)** | `96.56%` | **`98.35%`** | `69.54%` |
| **CLIP-ReID `ViT-B-16 (SIE+OLP)`** | Blind Global Baseline | `0%` | `679.6` | `—` | `80.66%` | `92.88%` | `95.29%` | `61.95%` |
| **CLIP-ReID `ViT-B-16 (SIE+OLP)`** | **Tiered (`τ = 0.96`)** | `53.44%` | `477.6` | **`-29.73%`** | `80.15%` | `92.88%` | `95.29%` | `61.67%` |
| **CLIP-ReID `ViT-B-16`** | Blind Global Baseline | `0%` | `679.6` | `—` | `79.90%` | `93.89%` | `97.58%` | `61.54%` |
| **CLIP-ReID `ViT-B-16`** | **Tiered (`τ = 0.95`)** | `51.02%` | `488.4` | **`-28.13%`** | **`80.41%` (`+0.51%`)** | **`94.02%`** | `97.58%` | `61.48%` |
| **CLIP-ReID `ViT-B-16`** | Tiered (`τ = 0.94`) | `66.92%` | `423.9` | **`-37.63%`** | `79.64%` | **`94.02%`** | **`97.71%`** | `60.74%` |
| **TransReID `ViT-B (no SIE/JPM)`** | Blind Global Baseline | `0%` | `679.6` | `—` | `79.01%` | `93.13%` | `95.29%` | `57.47%` |
| **TransReID `ViT-B (no SIE/JPM)`** | **Tiered (`τ = 0.78`)** | `39.82%` | `530.6` | **`-21.92%`** | **`79.39%` (`+0.38%`)** | `93.13%` | `95.29%` | `57.46%` |
| **TransReID `ViT-B (JPM+SIE)`** | Blind Global Baseline | `0%` | `679.6` | `—` | `77.48%` | `92.11%` | `95.42%` | `56.98%` |
| **TransReID `ViT-B (JPM+SIE)`** | **Tiered (`τ = 0.80`)** | `51.27%` | `485.6` | **`-28.55%`** | **`77.61%` (`+0.13%`)** | `91.98%` | `95.42%` | `56.93%` |
| **OSNet `osnet_ain_x1_0`** | Blind Global Baseline | `0%` | `679.6` | `—` | `72.14%` | `87.79%` | `91.86%` | `47.64%` |
| **OSNet `osnet_ain_x1_0`** | **Tiered (`τ = 0.84`)** | `44.27%` | `516.0` | **`-24.08%`** | `72.01%` | `87.79%` | `91.86%` | `47.50%` |
| **OSNet `osnet_ibn_x1_0`** | Blind Global Baseline | `0%` | `679.6` | `—` | `67.56%` | `85.75%` | `91.35%` | `46.48%` |
| **OSNet `osnet_ibn_x1_0`** | **Tiered (`τ = 0.78`)** | `64.50%` | `435.6` | **`-35.91%`** | **`68.07%` (`+0.51%`)** | **`85.88%`** | `91.09%` | `45.75%` |
| **CLIP-ReID `RN50`** | Blind Global Baseline | `0%` | `679.6` | `—` | `63.99%` | `83.46%` | `89.31%` | `39.61%` |
| **CLIP-ReID `RN50`** | **Tiered (`τ = 0.94`)** | `44.91%` | `511.4` | **`-24.76%`** | `63.99%` | `83.21%` | `89.31%` | `39.45%` |

---

## 7. Final Conclusions & Recommendations for ReID-360

1. **Primary Accuracy Backbone for ReID-360**: **`TransReID-SSL (ViT-B/16+ICS)`** (`MSMT17_transreid_ssl_vit_base_ics.pth`, `768-D`) is our clear top recommendation when accuracy is prioritized:
   - Achieves **`86.77%` Global Rank-1** (`87.15%` with Tiered Topology Search at $\tau=0.94$), **`96.69%` Rank-5**, **`98.35%` Rank-10**, and **`71.95%` mAP**.
   - Achieves **`68.35%` Next-Camera Handoff Rank-1** (`+9.61%` over blind global search) and **`87.40%` Handoff Rank-5** while cutting candidate comparisons by **`-57.52%`**.
   - At $\tau = 0.90$, Tiered Search resolves **`80.03%` of all queries inside 1-hop neighbors** (`-45.56%` candidate comparisons) with **zero loss in Rank-1 (`86.77%`)**.
2. **Primary High-Speed / Edge Backbone for ReID-360**: **`OSNet AIN-x1.0`** (`osnet_ain_x1_0_msmt17.pth`, `512-D`, `2.17M` params, `16.49 MB`) is our top recommendation for low-VRAM or real-time multi-stream CPU/GPU edge deployment:
   - Runs at **`500.77 FPS`** (`1.997 ms/img`) using only **`184.66 MB` VRAM** while delivering **`72.14%` Global Rank-1** (`87.79%` Rank-5) and gaining **`+6.93%` Rank-1** (`37.48% → 44.41%`) from 1-hop camera topology.
3. **Topology-Aware Search Universally Boosts Every Model**:
   - Regardless of whether the backbone is a CNN (`OSNet`, `RN50`), a Vision-Language Transformer (`CLIP-ReID`), or a Self-Supervised Vision Transformer (`TransReID-SSL`), incorporating the physical Figure-3 camera adjacency graph reduces the handoff search space by **`-57.52%`** (and up to **`-83.11%`** at bottleneck entrances like Camera 4) while boosting Next-Camera Handoff Rank-1 by **`+5.67%` to `+9.61%`** and Rank-5 by **`+8.66%` to `+11.81%`**.
