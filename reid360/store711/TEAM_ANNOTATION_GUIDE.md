# 711 Super Store — Team Handoff & Annotation Guide (Abdullah · Taha · Arham)

Welcome **Taha** (`Slice 2: 40–80 min`) and **Arham** (`Slice 3: 80–120 min`)!  
Everything runs **100% locally on your own NVIDIA GPU** using our **Camera-by-Camera Annotation Wizard** (`YOLO26l + TrackTrack (CVPR 2025) @ 5 FPS + TransReID-SSL + Rev 5.0 Topology`).

---

## 1. Slice & Branch Assignment
| Member | Slice Name | Video Window (Store Clock) | Git Branch (Push ONLY JSON here) | Milestone Goal |
| :--- | :--- | :--- | :--- | :--- |
| **Abdullah** | `slice_1_abdullah` | `0–42 min` (`20:00–20:42`) | `gt/slice1-abdullah` | `50+` subjects (no cap) |
| **Taha** | `slice_2_taha` | `38–82 min` (`20:38–21:22`) | `gt/slice2-taha` | `50+` subjects (no cap) |
| **Arham** | `slice_3_arham` | `78–120 min` (`21:18–22:00`) | `gt/slice3-arham` | `50+` subjects (no cap) |

*(The ±2 min overlaps at `40m` and `80m` are intentional so Abdullah can stitch boundary crossings cleanly at the end.)*

---

## 2. What You Receive & Exact Folder Placement
After cloning/pulling the private GitHub repo (`https://github.com/abdulehsan/Person-ReIdentification.git`), drop these **2 folders** into the repo's gitignored directories:

1. **Your 40-min slice video folder (`~10.3 GB`, 20 `.mp4` files + `slice_meta.json`):**
   - **Taha:** put inside `data/store711/slice_2_taha/`
   - **Arham:** put inside `data/store711/slice_3_arham/`
   *(Alternatively, keep it on ANY drive like `D:\711_slices\slice_2_taha` and pass `--videos-dir "D:\711_slices\slice_2_taha"` — or set it in the UI via **⚙ Slice & Paths**!)*
2. **Model weights (`~400 MB`):**
   - Put `yolo26l.pt` and the `TransReID-SSL` checkpoint into `weights/` at the repo root (already gitignored).

---

## 3. Exact Copy-Paste Commands

### Step 1 — Pull Code & Switch to Your Own Branch *(Never Touch `main`!)*
```powershell
git fetch origin
git checkout feat/711-store-pipeline
git pull origin feat/711-store-pipeline

# Taha:
git checkout -B gt/slice2-taha

# Arham:
git checkout -B gt/slice3-arham
```

### Step 2 — Launch the Camera-by-Camera Wizard Studio
You do **NOT** need to lock your GPU for an hour up front! Launch the Studio and click **`⚡ Extract This Camera`** to run `YOLO26l + TrackTrack @ 5 FPS + TransReID-SSL` **one camera at a time (~2 min each)**:

```powershell
# Taha:
.\.venv\Scripts\python.exe -m reid360.store711.run_store711 --slice slice_2_taha --reviewer taha --port 8060

# Arham:
.\.venv\Scripts\python.exe -m reid360.store711.run_store711 --slice slice_3_arham --reviewer arham --port 8060
```
*(If your slice videos are on another drive, add `--videos-dir "D:\path\to\slice_2_taha"`.)*

Open **`http://127.0.0.1:8060`** in Chrome!

*(Optional — if you prefer batch-extracting all 20 cameras in one terminal command with `Ctrl+C` pause/resume per camera:)*
```powershell
# Taha:
.\.venv\Scripts\python.exe -m reid360.store711.extractor --slice slice_2_taha --fps 5 --tracker tracktrack --run-embeddings

# Arham:
.\.venv\Scripts\python.exe -m reid360.store711.extractor --slice slice_3_arham --fps 5 --tracker tracktrack --run-embeddings
```

---

## 4. Fast Camera-by-Camera Annotation Workflow
1. **Top Strip (`C03 → C19 → C07 → C20 → C18 → C17 → C02 → ...`):** Start with **`C03` (Main Entrance)** and finish **1 camera at a time** (`✓ Mark Camera Done`).
2. **Inside Camera 1 (`C03`):**
   - Walk down the left queue in **⏱ Time Flow**.
   - **Bad/wrong frame?** Hover any crop and click **`✕`** to drop it (or click crop → **`🎥 View Full CCTV Scene`** / **`🗑 Remove Outlier Crop`**).
   - **Same person split by occlusion?** Open the **`🔗 Same-Cam Splits`** tab on the right (`TransReID-SSL`), check matching splits, and press **`N`** (`Merge & Register New Subject`) — this also automatically logs Tracker Fragmentation!
   - Press **`S`** to Skip or **`X`** for Noise/Mannequin. Press **`W`** anytime to watch the clip with live YOLO + TrackTrack boxes.
3. **Inside Camera 2+ (`C19`, `C07`, `C18`, `C02`, ...):**
   - Switch the left queue to **`⚡ Best Matches`** to float tracklets matching your registered subjects straight to the top!
   - Press **`1`–`5`** to confirm a match (`🎯 Match Known Subjects`), **`N`** for a new subject, or **`S`** to skip.
   - Open **`👥 Subjects & Merge`** anytime to merge duplicate subjects or export **🎬 HD Rev 5.0 Journey Videos**.
4. **Milestone Goal:** Aim for **at least `50` subjects** (or all if fewer in your slice). There is **no cap at 50** — you can keep going or resume anytime.

---

## 5. Push ONLY Your Tiny JSON Back to Your Branch
Click **`☁ Branch Sync`** in the top bar for copy-paste commands, or run:

```powershell
# Taha:
git add reid360/store711/annotations/gt_slice_2_taha_taha.json
git commit -m "data(taha): verified subjects for slice 2"
git push -u origin gt/slice2-taha

# Arham:
git add reid360/store711/annotations/gt_slice_3_arham_arham.json
git commit -m "data(arham): verified subjects for slice 3"
git push -u origin gt/slice3-arham
```

**Important Rules:**
- **NEVER push to `main`**, and **NEVER commit videos, crops, `.npy`, or weights** (`.gitignore` + GitHub Actions CI automatically blocks leaks and validates zero double-tracking!).
- Tell Abdullah when you push — he will inspect your branch, verify quality, and stitch the `40m` / `80m` overlaps into the final 2-hour master Ground Truth!
