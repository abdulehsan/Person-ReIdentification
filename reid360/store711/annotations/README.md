# 711 Super Store — Ground-Truth Annotations (`gt/slice*` branches)

Only lightweight Ground-Truth JSON files (`< 500 KB`, zero video/image pixels) belong in this folder:

| Branch | File | Slice Window | Owner |
| :--- | :--- | :--- | :--- |
| `gt/slice1-abdullah` | `gt_slice1_abdullah.json` | `20:00 – 20:42` (`0–40m` + `2m` buffer) | Abdullah |
| `gt/slice2-taha` | `gt_slice2_taha.json` | `20:38 – 21:22` (`40–80m` ± `2m` buffer) | Taha |
| `gt/slice3-arham` | `gt_slice3_arham.json` | `21:18 – 22:00` (`80–120m` + `2m` buffer) | Arham |

Never commit `.mp4`, `.jpg`, `.npy`, or model weights. GitHub Actions automatically validates every push.
