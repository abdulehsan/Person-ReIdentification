"""Real-time Multi-Camera YOLO26l + Per-Camera BoT-SORT + Topology Re-ID Pipeline.

Key architectural guarantees:
  1. Single shared GPU YOLO26l detector runs live on every active camera frame,
     detecting ALL people (subject + all bystanders).
  2. Eight independent BoT-SORT instances (one per camera, gmc_method=None for
     static CCTV) track people locally inside each camera.
  3. Live Re-ID Engine (OSNet AIN-x1.0 or TransReID-SSL ViT-B/16+ICS) extracts
     embeddings for every active BoT-SORT track and resolves camera-local IDs
     back to persistent Global IDs (P-0001, P-0002, ...) using Topology-Aware
     Cosine Matching across 1-hop physical camera neighbors.
  4. When a person enters a new camera and BoT-SORT assigns a new local track ID
     (e.g. T-04), the resolver explicitly logs and surfaces the live handoff event
     ("BoT-SORT C5:T-04 -> Restored Global ID P-0001 · 91.2% via 1-Hop C7->C5").
"""

from __future__ import annotations

import base64
import collections
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from .feed_manager import CAMERA_NAMES, REPO_ROOT, SAIVTFeedManager, SubjectTimeline
from .reid_engine import LiveReIDEngine
from .video_enhance import enhance_frame

DEFAULT_YOLO_WEIGHTS = os.path.join(REPO_ROOT, "weights", "yolo26l.pt")


def _encode_thumb_b64(bgr_crop: np.ndarray, max_h: int = 120) -> str:
    h, w = bgr_crop.shape[:2]
    if h > max_h:
        scale = max_h / float(h)
        bgr_crop = cv2.resize(
            bgr_crop, (max(1, int(w * scale)), max_h), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", bgr_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


@dataclass
class LocalTrackState:
    cam_id: int
    local_id: int
    first_frame: int
    last_frame: int
    frames_seen: int = 0
    emb_sum: Optional[np.ndarray] = None
    emb_count: int = 0
    global_id: Optional[str] = None
    match_score: float = 0.0
    match_via_1hop: bool = False
    reid_status: str = "RESOLVING"  # RESOLVING | NEW | HANDOFF | RECOVERED | TRACKING
    handoff_flash_until: int = 0  # timeline frame until handoff banner badge stays lit
    best_crop_area: float = 0.0
    best_crop_b64: str = ""
    last_box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_conf: float = 0.0
    last_reid_check_count: int = 0

    def mean_embedding(self) -> Optional[np.ndarray]:
        if self.emb_sum is None or self.emb_count == 0:
            return None
        v = self.emb_sum / float(self.emb_count)
        n = float(np.linalg.norm(v))
        return (v / max(n, 1e-12)).astype(np.float32)


@dataclass
class GlobalIdentity:
    global_id: str
    numeric_id: int
    first_cam: int
    first_frame: int
    last_cam: int
    last_frame: int
    proto: np.ndarray
    bank: List[np.ndarray] = field(default_factory=list)
    cam_protos: Dict[int, np.ndarray] = field(default_factory=dict)
    thumbnail_b64: str = ""
    latest_crop_b64: str = ""
    best_area: float = 0.0
    confidence: float = 1.0
    is_subject_gt: bool = False
    # [{cam_id, zone, entry_frame, exit_frame, local_id, confidence, handoff_type, from_cam}]
    trail: List[Dict] = field(default_factory=list)
    active_cams: Dict[int, int] = field(default_factory=dict)  # cam_id -> local_id
    total_frames: int = 0

    def update_embedding(self, cam_id: int, emb: np.ndarray) -> None:
        # Smooth prototype EMA + multi-view bank (keeps diverse camera angles!)
        merged = 0.78 * self.proto + 0.22 * emb
        self.proto = (merged / max(float(np.linalg.norm(merged)), 1e-12)).astype(np.float32)

        if cam_id not in self.cam_protos:
            self.cam_protos[cam_id] = emb.copy()
        else:
            cm = 0.75 * self.cam_protos[cam_id] + 0.25 * emb
            self.cam_protos[cam_id] = (cm / max(float(np.linalg.norm(cm)), 1e-12)).astype(np.float32)

        if len(self.bank) < 14:
            # Only add if sufficiently distinct or bank still small
            if not self.bank or max(float(np.dot(emb, b)) for b in self.bank) < 0.94:
                self.bank.append(emb.copy())
        else:
            # Replace oldest non-first view occasionally
            sims = [float(np.dot(emb, b)) for b in self.bank]
            if max(sims) < 0.92:
                self.bank[1 + (self.total_frames % (len(self.bank) - 1))] = emb.copy()

    def similarity(self, emb: np.ndarray) -> float:
        s_proto = float(np.dot(emb, self.proto))
        if not self.bank:
            return s_proto
        bank_sims = sorted((float(np.dot(emb, b)) for b in self.bank), reverse=True)
        top_bank = float(np.mean(bank_sims[:2]))
        return max(s_proto, 0.55 * top_bank + 0.45 * s_proto)


class MultiCamReIDPipeline:
    """Real-time GPU YOLO26l + 8x BoT-SORT + Topology-Guided Global Re-ID engine."""

    def __init__(
        self,
        feed_manager: SAIVTFeedManager,
        yolo_weights: str = DEFAULT_YOLO_WEIGHTS,
        reid_model: str = "osnet_ain_x1_0",
    ) -> None:
        self.feeds = feed_manager
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_weights = yolo_weights
        self.yolo = YOLO(yolo_weights)
        self.reid = LiveReIDEngine(reid_model)
        self._lock = threading.Lock()

        # Live runtime settings (editable from UI!)
        self.enhance_video: bool = True
        self.topology_gating: bool = True
        self.strict_topology: bool = False
        self.reid_threshold: float = 0.63
        self.yolo_conf: float = 0.35
        self.show_gt_box: bool = False
        self.timeout_frames: int = 120  # alert if target missing > 120 frames (~4.8s)

        # Active session state
        self.subject_id: int = 1
        self.timeline: SubjectTimeline = self.feeds.get_timeline(1)
        self.step_idx: int = 0
        self.target_global_id: Optional[str] = None
        self.next_global_num: int = 1

        # Per-camera BoT-SORT instances & tracking registries
        self.cam_trackers: Dict[int, BOTSORT] = {}
        self.local_tracks: Dict[Tuple[int, int], LocalTrackState] = {}
        self.identities: Dict[str, GlobalIdentity] = {}
        self.events: List[Dict] = []
        self.alerts: List[Dict] = []

        # Cached latest rendered frames (JPEG bytes) per camera & metadata snapshot
        self.latest_cam_jpegs: Dict[int, bytes] = {}
        self.latest_cam_boxes: Dict[int, List[Dict]] = {c: [] for c in range(1, 9)}
        self.latest_active_cams: List[int] = []
        self.latest_frame_num: int = 0

        # Performance telemetry
        self.last_yolo_ms: float = 0.0
        self.last_reid_ms: float = 0.0
        self.last_enhance_ms: float = 0.0
        self.last_total_ms: float = 0.0
        self.fps_ema: float = 0.0

        self._init_botsort_args()
        self.reset_session(subject_id=1)

    def _init_botsort_args(self) -> None:
        cfg = YAML.load(check_yaml("botsort.yaml"))
        cfg["gmc_method"] = None  # Static CCTV cameras -> 5x faster & zero false drift
        cfg["track_high_thresh"] = 0.30
        cfg["track_low_thresh"] = 0.12
        cfg["new_track_thresh"] = 0.32
        cfg["track_buffer"] = 35
        cfg["match_thresh"] = 0.80
        cfg["with_reid"] = False
        self._botsort_cfg = cfg

    def _make_cam_tracker(self) -> BOTSORT:
        return BOTSORT(IterableSimpleNamespace(**self._botsort_cfg))

    def reset_session(self, subject_id: Optional[int] = None) -> None:
        with self._lock:
            if subject_id is not None:
                self.subject_id = int(subject_id)
                self.timeline = self.feeds.get_timeline(self.subject_id)
            self.step_idx = 0
            self.target_global_id = None
            self.next_global_num = 1
            self.cam_trackers = {c: self._make_cam_tracker() for c in range(1, 9)}
            self.local_tracks.clear()
            self.identities.clear()
            self.events.clear()
            self.alerts.clear()
            self.latest_cam_boxes = {c: [] for c in range(1, 9)}
            self.latest_active_cams = []
            self.latest_frame_num = self.timeline.t_min

            # Seed standby ambient frames for all 8 cameras so the 8-cam wall is never blank
            for c in range(1, 9):
                p = self.feeds.get_ambient_frame_path(c)
                if p and os.path.isfile(p):
                    raw = cv2.imread(p)
                    if raw is not None:
                        img = enhance_frame(raw, enabled=self.enhance_video)
                        self._draw_standby_banner(img, c)
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        if ok:
                            self.latest_cam_jpegs[c] = buf.tobytes()

    def switch_reid_model(self, model_name: str) -> None:
        self.reid.load_model(model_name)
        self.reset_session(self.subject_id)

    def _draw_standby_banner(self, img: np.ndarray, cam_id: int) -> None:
        # Subtle dark tint on standby feed so active cameras visually pop
        img[:] = (img.astype(np.float32) * 0.45).astype(np.uint8)
        cv2.putText(
            img,
            f"CAM {cam_id:02d}  STANDBY",
            (18, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (203, 213, 225),
            2,
            cv2.LINE_AA,
        )

    def step_next(self, frame_stride: int = 2) -> Dict:
        """Advance timeline by frame_stride steps and run full live GPU pipeline."""
        with self._lock:
            steps = self.timeline.timeline_steps
            if not steps:
                return self.get_state_snapshot()
            if self.step_idx >= len(steps):
                self.step_idx = 0
                # Loop cleanly from beginning
                self.cam_trackers = {c: self._make_cam_tracker() for c in range(1, 9)}
                self.local_tracks.clear()
                self.identities.clear()
                self.events.clear()
                self.alerts.clear()
                self.target_global_id = None
                self.next_global_num = 1

            frame_num = steps[self.step_idx]
            self.step_idx = min(len(steps), self.step_idx + max(1, frame_stride))
            return self._process_timeline_frame_locked(frame_num)

    def seek_to_step(self, step_index: int) -> Dict:
        with self._lock:
            steps = self.timeline.timeline_steps
            if not steps:
                return self.get_state_snapshot()
            idx = max(0, min(len(steps) - 1, int(step_index)))
            if idx < self.step_idx:
                # Rewinding resets tracker cleanly so BoT-SORT & Re-ID replay honestly
                self.cam_trackers = {c: self._make_cam_tracker() for c in range(1, 9)}
                self.local_tracks.clear()
                self.identities.clear()
                self.events.clear()
                self.alerts.clear()
                self.target_global_id = None
                self.next_global_num = 1
            self.step_idx = idx
            frame_num = steps[idx]
            self.step_idx = min(len(steps), idx + 1)
            return self._process_timeline_frame_locked(frame_num)

    def _process_timeline_frame_locked(self, frame_num: int) -> Dict:
        t0 = time.perf_counter()
        self.latest_frame_num = frame_num
        active_paths = self.feeds.get_active_frames_at(self.timeline, frame_num)
        self.latest_active_cams = sorted(active_paths.keys())

        # Clear active boxes on inactive cameras and mark standby visuals
        for c in range(1, 9):
            if c not in active_paths:
                self.latest_cam_boxes[c] = []
                # Clear stale active_cams flags from identities
                for gid_obj in self.identities.values():
                    gid_obj.active_cams.pop(c, None)

        if not active_paths:
            return self.get_state_snapshot()

        # 1. Read & Enhance active camera frames
        t_enh0 = time.perf_counter()
        cam_imgs: Dict[int, np.ndarray] = {}
        cam_raw_shapes: Dict[int, Tuple[int, int]] = {}
        for c, path in active_paths.items():
            raw = cv2.imread(path)
            if raw is None:
                continue
            cam_raw_shapes[c] = (raw.shape[1], raw.shape[0])
            cam_imgs[c] = enhance_frame(raw, enabled=self.enhance_video)
        self.last_enhance_ms = (time.perf_counter() - t_enh0) * 1000.0

        # 2. Run LIVE GPU YOLO26l batched across all currently active cameras!
        t_yolo0 = time.perf_counter()
        ordered_cams = sorted(cam_imgs.keys())
        imgs_list = [cam_imgs[c] for c in ordered_cams]
        yolo_results = self.yolo.predict(
            imgs_list,
            classes=[0],
            conf=self.yolo_conf,
            iou=0.55,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        self.last_yolo_ms = (time.perf_counter() - t_yolo0) * 1000.0

        # 3. Update per-camera BoT-SORT trackers & collect person crops for live Re-ID
        crop_queue: List[np.ndarray] = []
        crop_keys: List[Tuple[int, int, Tuple[float, float, float, float], float]] = []
        active_cam_tracks: Dict[int, List[Tuple[int, Tuple[float, float, float, float], float]]] = {
            c: [] for c in ordered_cams
        }

        for c, res in zip(ordered_cams, yolo_results):
            img = cam_imgs[c]
            h, w = img.shape[:2]
            boxes_obj = res.boxes.cpu()
            tracked = self.cam_trackers[c].update(boxes_obj, img)
            # tracked rows: [x1, y1, x2, y2, track_id, score, cls, idx]
            if tracked is None or len(tracked) == 0:
                continue
            for row in tracked:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                tid = int(row[4])
                score = float(row[5])
                ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
                ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
                bw, bh = ix2 - ix1, iy2 - iy1
                if bw < 20 or bh < 42:
                    continue
                active_cam_tracks[c].append((tid, (x1, y1, x2, y2), score))
                crop = img[iy1:iy2, ix1:ix2]
                if crop.size > 0:
                    crop_queue.append(crop)
                    crop_keys.append((c, tid, (x1, y1, x2, y2), score))

        # 4. Run LIVE GPU Re-ID embedding extraction in a single batched pass
        t_reid0 = time.perf_counter()
        embs = self.reid.extract_crops(crop_queue) if crop_queue else np.zeros((0, self.reid.dim), dtype=np.float32)
        self.last_reid_ms = (time.perf_counter() - t_reid0) * 1000.0

        # Refresh active_cams sets for current active cameras
        for c in ordered_cams:
            for g in self.identities.values():
                g.active_cams.pop(c, None)

        # 5. Update LocalTrackStates & run Topology-Guided Global ID Resolution
        for idx, (c, tid, box, conf) in enumerate(crop_keys):
            emb = embs[idx]
            key = (c, tid)
            st = self.local_tracks.get(key)
            if st is None:
                st = LocalTrackState(
                    cam_id=c,
                    local_id=tid,
                    first_frame=frame_num,
                    last_frame=frame_num,
                )
                self.local_tracks[key] = st

            st.last_frame = frame_num
            st.frames_seen += 1
            st.last_box = box
            st.last_conf = conf
            if st.emb_sum is None:
                st.emb_sum = emb.copy()
            else:
                st.emb_sum = st.emb_sum + emb
            st.emb_count += 1

            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if area > st.best_crop_area or not st.best_crop_b64:
                st.best_crop_area = area
                st.best_crop_b64 = _encode_thumb_b64(crop_queue[idx])

            self._resolve_global_id_locked(st, emb, crop_queue[idx], frame_num)

        # 6. Auto-lock onto the Subject of Interest (first track matching GT ROI in earliest cam)
        if self.target_global_id is None:
            self._auto_select_subject_target_locked(frame_num, ordered_cams)

        # 7. Check missing-target timeout alert
        self._update_alerts_locked(frame_num)

        # 8. Render crisp HUD-annotated frames (Target Color vs Bystander Color!)
        for c in ordered_cams:
            img = cam_imgs[c].copy()
            frame_boxes_meta = []
            gt_box = self.timeline.gt_boxes.get(c, {}).get(frame_num)
            if self.show_gt_box and gt_box is not None:
                cv2.rectangle(img, (gt_box[0], gt_box[1]), (gt_box[2], gt_box[3]), (250, 204, 21), 1, cv2.LINE_AA)

            for tid, box, conf in active_cam_tracks[c]:
                st = self.local_tracks.get((c, tid))
                gid = st.global_id if st else None
                is_target = bool(gid and gid == self.target_global_id)
                is_handoff = bool(st and frame_num <= st.handoff_flash_until)
                self._draw_person_box(img, box, tid, st, is_target, is_handoff, conf)
                frame_boxes_meta.append(
                    {
                        "cam_id": c,
                        "local_id": tid,
                        "global_id": gid,
                        "is_target": is_target,
                        "status": st.reid_status if st else "RESOLVING",
                        "conf": round(conf, 3),
                        "match_score": round(st.match_score, 3) if st else 0.0,
                        "via_1hop": bool(st.match_via_1hop) if st else False,
                        "box": [round(v, 1) for v in box],
                        "img_w": img.shape[1],
                        "img_h": img.shape[0],
                    }
                )

            self.latest_cam_boxes[c] = frame_boxes_meta
            self._draw_cam_hud(img, c, frame_num, len(active_cam_tracks[c]))
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok:
                self.latest_cam_jpegs[c] = buf.tobytes()

        self.last_total_ms = (time.perf_counter() - t0) * 1000.0
        inst_fps = 1000.0 / max(self.last_total_ms, 1.0)
        self.fps_ema = inst_fps if self.fps_ema == 0.0 else (0.75 * self.fps_ema + 0.25 * inst_fps)
        return self.get_state_snapshot()

    def _resolve_global_id_locked(
        self,
        st: LocalTrackState,
        live_emb: np.ndarray,
        live_crop: np.ndarray,
        frame_num: int,
    ) -> None:
        mean_emb = st.mean_embedding()
        if mean_emb is None:
            return

        # If already assigned to a Global ID, keep updating its representation & trail
        if st.global_id is not None and st.global_id in self.identities:
            g = self.identities[st.global_id]
            g.last_cam = st.cam_id
            g.last_frame = frame_num
            g.total_frames += 1
            g.active_cams[st.cam_id] = st.local_id
            g.update_embedding(st.cam_id, live_emb)
            if st.best_crop_area > g.best_area:
                g.best_area = st.best_crop_area
                g.thumbnail_b64 = st.best_crop_b64
            g.latest_crop_b64 = _encode_thumb_b64(live_crop)
            # Extend latest trail segment for this camera
            for seg in reversed(g.trail):
                if seg["cam_id"] == st.cam_id and seg["local_id"] == st.local_id:
                    seg["exit_frame"] = frame_num
                    break
            return

        # Frame 1 of a fresh BoT-SORT local track: show live RESOLVING state so user
        # clearly sees BoT-SORT assign a local track ID BEFORE ReID-360 matches it!
        if st.frames_seen < 2:
            st.reid_status = "RESOLVING"
            return

        # Match against Global Identity Registry using Topology-Aware Cosine Similarity
        neighbors = set(self.feeds.get_neighbors(st.cam_id))
        best_g: Optional[GlobalIdentity] = None
        best_eff_score: float = -1.0
        best_raw_sim: float = -1.0
        best_is_1hop: bool = False

        for g in self.identities.values():
            # Two simultaneously active tracks in the SAME camera cannot share a Global ID
            if st.cam_id in g.active_cams and g.active_cams[st.cam_id] != st.local_id:
                continue

            raw_sim = g.similarity(mean_emb)
            # Check if candidate was seen in a physical 1-hop neighbor (or same cam recently)
            recent_cams = {g.last_cam} | set(g.active_cams.keys())
            is_1hop = bool(recent_cams & neighbors)
            is_same_cam_reentry = (g.last_cam == st.cam_id)

            if self.topology_gating:
                if self.strict_topology and not (is_1hop or is_same_cam_reentry):
                    continue
                boost = 0.045 if is_1hop else (0.03 if is_same_cam_reentry else -0.05)
                eff_score = raw_sim + boost
                req_thresh = self.reid_threshold if (is_1hop or is_same_cam_reentry) else (self.reid_threshold + 0.07)
            else:
                eff_score = raw_sim
                req_thresh = self.reid_threshold

            if raw_sim >= req_thresh and eff_score > best_eff_score:
                best_eff_score = eff_score
                best_raw_sim = raw_sim
                best_g = g
                best_is_1hop = is_1hop

        if best_g is not None:
            prev_cam = best_g.last_cam
            handoff_type = "CROSS_CAM_HANDOFF" if prev_cam != st.cam_id else "SAME_CAM_RECOVERED"
            st.global_id = best_g.global_id
            st.match_score = best_raw_sim
            st.match_via_1hop = best_is_1hop
            st.reid_status = "HANDOFF" if prev_cam != st.cam_id else "RECOVERED"
            st.handoff_flash_until = frame_num + 28

            best_g.last_cam = st.cam_id
            best_g.last_frame = frame_num
            best_g.confidence = best_raw_sim
            best_g.total_frames += 1
            best_g.active_cams[st.cam_id] = st.local_id
            best_g.update_embedding(st.cam_id, mean_emb)
            best_g.latest_crop_b64 = _encode_thumb_b64(live_crop)
            best_g.trail.append(
                {
                    "cam_id": st.cam_id,
                    "zone": CAMERA_NAMES.get(st.cam_id, f"Cam {st.cam_id}"),
                    "entry_frame": st.first_frame,
                    "exit_frame": frame_num,
                    "local_id": st.local_id,
                    "confidence": round(best_raw_sim * 100.0, 1),
                    "handoff_type": handoff_type,
                    "from_cam": prev_cam,
                    "via_1hop": best_is_1hop,
                }
            )
            self._push_event(
                event_type=handoff_type,
                global_id=best_g.global_id,
                cam_id=st.cam_id,
                from_cam=prev_cam,
                local_id=st.local_id,
                frame_num=frame_num,
                confidence=round(best_raw_sim * 100.0, 1),
                via_1hop=best_is_1hop,
                message=(
                    f"BoT-SORT C{st.cam_id}:T-{st.local_id:02d} re-linked to {best_g.global_id} "
                    f"({best_raw_sim*100:.1f}% · {'1-Hop ' if best_is_1hop else ''}C{prev_cam}→C{st.cam_id})"
                    if prev_cam != st.cam_id
                    else f"BoT-SORT C{st.cam_id}:T-{st.local_id:02d} recovered as {best_g.global_id} ({best_raw_sim*100:.1f}%)"
                ),
            )
            return

        # Give an unmatched track 1 extra frame to stabilize before minting a brand new Global ID
        if st.frames_seen < 3:
            st.reid_status = "RESOLVING"
            return

        gid = f"P-{self.next_global_num:04d}"
        num = self.next_global_num
        self.next_global_num += 1

        new_g = GlobalIdentity(
            global_id=gid,
            numeric_id=num,
            first_cam=st.cam_id,
            first_frame=st.first_frame,
            last_cam=st.cam_id,
            last_frame=frame_num,
            proto=mean_emb.copy(),
            bank=[mean_emb.copy()],
            cam_protos={st.cam_id: mean_emb.copy()},
            thumbnail_b64=st.best_crop_b64,
            latest_crop_b64=_encode_thumb_b64(live_crop),
            best_area=st.best_crop_area,
            confidence=1.0,
            trail=[
                {
                    "cam_id": st.cam_id,
                    "zone": CAMERA_NAMES.get(st.cam_id, f"Cam {st.cam_id}"),
                    "entry_frame": st.first_frame,
                    "exit_frame": frame_num,
                    "local_id": st.local_id,
                    "confidence": 100.0,
                    "handoff_type": "INITIAL_LOCK",
                    "from_cam": None,
                    "via_1hop": False,
                }
            ],
            active_cams={st.cam_id: st.local_id},
            total_frames=st.frames_seen,
        )
        self.identities[gid] = new_g
        st.global_id = gid
        st.match_score = 1.0
        st.reid_status = "NEW"
        self._push_event(
            event_type="NEW_IDENTITY",
            global_id=gid,
            cam_id=st.cam_id,
            from_cam=None,
            local_id=st.local_id,
            frame_num=frame_num,
            confidence=100.0,
            via_1hop=False,
            message=f"Registered new Global ID {gid} from BoT-SORT C{st.cam_id}:T-{st.local_id:02d}",
        )

    def _auto_select_subject_target_locked(self, frame_num: int, ordered_cams: List[int]) -> None:
        best_gid = None
        best_iou = 0.25
        for c in ordered_cams:
            gt = self.timeline.gt_boxes.get(c, {}).get(frame_num)
            if gt is None:
                continue
            for (cam_id, _), st in self.local_tracks.items():
                if cam_id != c or st.last_frame != frame_num or not st.global_id:
                    continue
                iou = _box_iou(st.last_box, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gid = st.global_id
        if best_gid and best_gid in self.identities:
            self.target_global_id = best_gid
            self.identities[best_gid].is_subject_gt = True
            self._push_event(
                event_type="TARGET_LOCKED",
                global_id=best_gid,
                cam_id=self.identities[best_gid].last_cam,
                from_cam=None,
                local_id=0,
                frame_num=frame_num,
                confidence=100.0,
                via_1hop=False,
                message=f"Target of Interest auto-locked on {best_gid} (Subject {self.subject_id:03d})",
            )

    def _push_event(self, **ev) -> None:
        ev["id"] = f"EV-{len(self.events) + 1:04d}"
        self.events.insert(0, ev)
        if len(self.events) > 120:
            self.events.pop()

    def _update_alerts_locked(self, frame_num: int) -> None:
        if not self.target_global_id or self.target_global_id not in self.identities:
            return
        g = self.identities[self.target_global_id]
        gap = frame_num - g.last_frame
        if gap >= self.timeout_frames and not g.active_cams:
            # Avoid duplicating same gap alert
            if not self.alerts or self.alerts[0].get("last_seen_frame") != g.last_frame:
                preds = self.feeds.get_predicted_next(g.last_cam)
                expected = preds[0]["zone"] if preds else "Adjacent Zone"
                self.alerts.insert(
                    0,
                    {
                        "alert_id": f"A-{550 + len(self.alerts)}",
                        "global_id": g.global_id,
                        "last_cam": g.last_cam,
                        "last_zone": CAMERA_NAMES.get(g.last_cam, f"Cam {g.last_cam}"),
                        "expected_zone": expected,
                        "gap_frames": gap,
                        "gap_sec": round(gap / 25.0, 1),
                        "last_seen_frame": g.last_frame,
                        "status": "ACTIVE",
                    },
                )
        elif g.active_cams:
            # Resolve open alerts once target reappears!
            for a in self.alerts:
                if a["global_id"] == g.global_id and a["status"] == "ACTIVE":
                    a["status"] = "RESOLVED"

    def _draw_person_box(
        self,
        img: np.ndarray,
        box: Tuple[float, float, float, float],
        local_id: int,
        st: Optional[LocalTrackState],
        is_target: bool,
        is_handoff: bool,
        conf: float,
    ) -> None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        gid = st.global_id if st else None

        # Distinct Color Coding (BriefCam / Verkada style):
        #   - Target of Interest: Vivid Crimson-Red / Coral Lock (BGR: 56, 66, 239) with corner brackets
        #   - Re-ID Handoff Flash (non-target): Emerald Green (BGR: 110, 185, 16)
        #   - Resolving BoT-SORT new local track: Warm Amber (BGR: 20, 158, 245)
        #   - Bystander (Tracked Global ID): Clean Slate-Cyan (BGR: 212, 162, 56)
        if is_target:
            color = (68, 68, 239)  # Vivid Red-Coral Target Lock
            thickness = 3
        elif gid is None:
            color = (11, 158, 245)  # Amber: BoT-SORT local track resolving
            thickness = 2
        elif is_handoff:
            color = (129, 185, 16)  # Emerald: Re-ID matched & restored!
            thickness = 2
        else:
            color = (196, 152, 56)  # Cool Steel-Blue: Bystander
            thickness = 2

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        # Target corner-bracket reticle for unmistakable instant visual focus
        if is_target:
            blen = max(10, min(22, (x2 - x1) // 4))
            for cx, cy, dx, dy in [
                (x1, y1, blen, blen),
                (x2, y1, -blen, blen),
                (x1, y2, blen, -blen),
                (x2, y2, -blen, -blen),
            ]:
                cv2.line(img, (cx, cy), (cx + dx, cy), (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy), (255, 255, 255), 2, cv2.LINE_AA)

        # Crisp readable pill label above box
        if gid is None:
            label = f"BoT T-{local_id:02d} · MATCHING..."
        elif is_target and is_handoff:
            label = f"TARGET {gid} · RE-ID {st.match_score*100:.0f}% (T-{local_id:02d})"
        elif is_target:
            label = f"TARGET {gid} · T-{local_id:02d}"
        elif is_handoff:
            label = f"{gid} · MATCH {st.match_score*100:.0f}% (T-{local_id:02d})"
        else:
            label = f"{gid} · T-{local_id:02d}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ly = max(th + 8, y1 - 4)
        cv2.rectangle(img, (x1, ly - th - 6), (x1 + tw + 10, ly + 2), color, -1)
        cv2.putText(
            img,
            label,
            (x1 + 5, ly - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_cam_hud(self, img: np.ndarray, cam_id: int, frame_num: int, n_det: int) -> None:
        h, w = img.shape[:2]
        # Top-left minimal telemetry chip
        cv2.rectangle(img, (10, 10), (156, 36), (15, 23, 42), -1)
        cv2.circle(img, (24, 23), 5, (34, 197, 94), -1)
        cv2.putText(
            img,
            f"CAM {cam_id:02d}  LIVE",
            (36, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        # Bottom-left frame counter & person count
        txt = f"F:{frame_num:04d}  |  PERSONS:{n_det}"
        cv2.rectangle(img, (10, h - 32), (210, h - 8), (15, 23, 42), -1)
        cv2.putText(
            img,
            txt,
            (18, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    def set_target(self, global_id: Optional[str]) -> None:
        with self._lock:
            if global_id is None or global_id in self.identities:
                self.target_global_id = global_id

    def query_by_image(self, image_bytes: bytes) -> List[Dict]:
        q_emb = self.reid.extract_image_bytes(image_bytes)
        with self._lock:
            ranked = []
            for g in self.identities.values():
                sim = g.similarity(q_emb)
                ranked.append(
                    {
                        "global_id": g.global_id,
                        "similarity": round(sim * 100.0, 1),
                        "last_cam": g.last_cam,
                        "last_zone": CAMERA_NAMES.get(g.last_cam, f"Cam {g.last_cam}"),
                        "last_frame": g.last_frame,
                        "thumbnail": g.thumbnail_b64,
                        "latest_crop": g.latest_crop_b64,
                        "trail_len": len(g.trail),
                    }
                )
            ranked.sort(key=lambda x: -x["similarity"])
            if ranked:
                self.target_global_id = ranked[0]["global_id"]
            return ranked[:8]

    def get_cam_jpeg(self, cam_id: int) -> Optional[bytes]:
        return self.latest_cam_jpegs.get(cam_id)

    def get_state_snapshot(self) -> Dict:
        steps = self.timeline.timeline_steps
        identities_list = []
        for g in sorted(
            self.identities.values(),
            key=lambda x: (x.global_id != self.target_global_id, -len(x.active_cams), -x.last_frame),
        ):
            preds = self.feeds.get_predicted_next(g.last_cam)
            identities_list.append(
                {
                    "global_id": g.global_id,
                    "is_target": g.global_id == self.target_global_id,
                    "is_subject_gt": g.is_subject_gt,
                    "active": bool(g.active_cams),
                    "active_cams": sorted(g.active_cams.keys()),
                    "first_cam": g.first_cam,
                    "first_frame": g.first_frame,
                    "last_cam": g.last_cam,
                    "last_zone": CAMERA_NAMES.get(g.last_cam, f"Cam {g.last_cam}"),
                    "last_frame": g.last_frame,
                    "confidence": round(g.confidence * 100.0, 1),
                    "total_frames": g.total_frames,
                    "thumbnail": g.thumbnail_b64,
                    "latest_crop": g.latest_crop_b64,
                    "trail": g.trail,
                    "predicted_next": preds[:3],
                }
            )

        vram_mb = (
            round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "subject_id": self.subject_id,
            "step_idx": self.step_idx,
            "total_steps": len(steps),
            "frame_num": self.latest_frame_num,
            "t_min": self.timeline.t_min,
            "t_max": self.timeline.t_max,
            "active_cams": self.latest_active_cams,
            "camera_sequence": self.timeline.camera_sequence,
            "target_global_id": self.target_global_id,
            "identities": identities_list,
            "cam_boxes": self.latest_cam_boxes,
            "events": self.events[:30],
            "alerts": self.alerts[:12],
            "settings": {
                "enhance_video": self.enhance_video,
                "topology_gating": self.topology_gating,
                "strict_topology": self.strict_topology,
                "reid_threshold": self.reid_threshold,
                "yolo_conf": self.yolo_conf,
                "show_gt_box": self.show_gt_box,
                "reid_model": self.reid.model_name,
            },
            "telemetry": {
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "vram_mb": vram_mb,
                "yolo_ms": round(self.last_yolo_ms, 1),
                "reid_ms": round(self.last_reid_ms, 1),
                "enhance_ms": round(self.last_enhance_ms, 1),
                "total_ms": round(self.last_total_ms, 1),
                "fps": round(self.fps_ema, 1),
                "num_identities": len(self.identities),
                "num_handoffs": sum(1 for e in self.events if e["event_type"] == "CROSS_CAM_HANDOFF"),
            },
        }

    def export_annotated_mp4(self, out_path: str, frame_stride: int = 2, fps: int = 12) -> Dict:
        """Render a crisp 1280x720 MP4 showing the active camera + live BoT-SORT->ReID handoff."""
        self.reset_session(self.subject_id)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (1280, 720)
        )
        total = len(self.timeline.timeline_steps)
        frames_written = 0
        try:
            while self.step_idx < total:
                snap = self.step_next(frame_stride=frame_stride)
                # Pick primary active camera (prefer target's current camera!)
                primary_cam = None
                tid = snap["target_global_id"]
                if tid:
                    for it in snap["identities"]:
                        if it["global_id"] == tid and it["active_cams"]:
                            primary_cam = it["active_cams"][-1]
                            break
                if primary_cam is None and snap["active_cams"]:
                    primary_cam = snap["active_cams"][0]
                if primary_cam is None:
                    continue
                jb = self.get_cam_jpeg(primary_cam)
                if not jb:
                    continue
                arr = np.frombuffer(jb, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                canvas = np.full((720, 1280, 3), (248, 250, 252), dtype=np.uint8)
                # Left main video feed (920 x 690)
                main_resized = cv2.resize(frame, (896, 680), interpolation=cv2.INTER_LANCZOS4)
                canvas[20:700, 20:916] = main_resized
                # Right side telemetry panel
                cv2.rectangle(canvas, (932, 20), (1260, 700), (15, 23, 42), -1)
                cv2.putText(canvas, "ReID-360 LIVE PIPELINE", (952, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"Subject {self.subject_id:03d} | F:{snap['frame_num']}", (952, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Active: {CAMERA_NAMES.get(primary_cam, '')}", (952, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 189, 248), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Target: {tid or 'Detecting...'}", (952, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (96, 165, 250), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"Handoffs: {snap['telemetry']['num_handoffs']} | IDs: {snap['telemetry']['num_identities']}", (952, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (52, 211, 153), 1, cv2.LINE_AA)
                cv2.putText(canvas, "RECENT RE-ID EVENTS:", (952, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
                y_ev = 254
                for ev in snap["events"][:10]:
                    msg = ev["message"][:38]
                    col = (52, 211, 153) if ev["event_type"] == "CROSS_CAM_HANDOFF" else (203, 213, 225)
                    cv2.putText(canvas, msg, (952, y_ev), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
                    y_ev += 28
                writer.write(canvas)
                frames_written += 1
        finally:
            writer.release()
        return {"path": out_path, "frames": frames_written, "handoffs": snap["telemetry"]["num_handoffs"]}
