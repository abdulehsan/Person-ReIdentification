"""Live GPU Re-ID feature extraction engine for ReID-360 Studio.

Supports hot-swapping between our top MSMT17 benchmarked models:
  - osnet_ain_x1_0            (512-D, 500 FPS, ultra-low VRAM)
  - transreid_ssl_vit_base_ics (768-D, 86.77% Rank-1 accuracy champion)
"""

from __future__ import annotations

import collections.abc
import importlib.util
import io
import os
import sys
import threading
import types
from typing import Dict, List

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WEIGHTS_DIR = os.path.join(REPO_ROOT, "weights")
TORCHREID_MODELS_DIR = os.path.join(
    REPO_ROOT, "Repos", "deep-person-reid", "torchreid", "models"
)
TRANSREID_SSL_DIR = os.path.join(REPO_ROOT, "Repos", "TransReID-SSL", "transreid_pytorch")

MODEL_SPECS: Dict[str, Dict] = {
    "osnet_ain_x1_0": {
        "display_name": "OSNet AIN-x1.0 (MSMT17 · 500 FPS)",
        "short_name": "OSNet AIN-x1.0",
        "dim": 512,
        "weights": os.path.join(WEIGHTS_DIR, "osnet_ain_x1_0_msmt17.pth"),
        "rank1": "80.23%",
        "fps": "500.8 FPS",
        "size": (256, 128),
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "transreid_ssl_vit_base_ics": {
        "display_name": "TransReID-SSL ViT-B/16+ICS (MSMT17 · #1 Accuracy)",
        "short_name": "TransReID-SSL ViT-B/16",
        "dim": 768,
        "weights": os.path.join(WEIGHTS_DIR, "MSMT17_transreid_ssl_vit_base_ics.pth"),
        "rank1": "86.77%",
        "fps": "153.2 FPS",
        "size": (384, 128),
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "cfg_file": os.path.join(
            TRANSREID_SSL_DIR, "configs", "msmt17", "vit_base_ics_384.yml"
        ),
    },
}


def _ensure_torch_six() -> None:
    if "torch._six" not in sys.modules:
        six_mod = types.ModuleType("torch._six")
        six_mod.container_abcs = collections.abc
        six_mod.string_classes = (str, bytes)
        six_mod.int_classes = (int,)
        six_mod.FileNotFoundError = FileNotFoundError
        sys.modules["torch._six"] = six_mod


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


class LiveReIDEngine:
    """Thread-safe GPU Re-ID feature extractor with hot model switching."""

    def __init__(self, model_name: str = "osnet_ain_x1_0") -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name: str = ""
        self.model = None
        self.transform = None
        self.dim: int = 512
        self.load_model(model_name)

    def list_models(self) -> List[Dict]:
        out = []
        for k, spec in MODEL_SPECS.items():
            out.append(
                {
                    "id": k,
                    "display_name": spec["display_name"],
                    "short_name": spec["short_name"],
                    "dim": spec["dim"],
                    "rank1": spec["rank1"],
                    "fps": spec["fps"],
                    "available": os.path.isfile(spec["weights"]),
                    "active": k == self.model_name,
                }
            )
        return out

    def load_model(self, model_name: str) -> None:
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unsupported Re-ID model: {model_name}")
        with self._lock:
            if self.model_name == model_name and self.model is not None:
                return
            spec = MODEL_SPECS[model_name]
            if not os.path.isfile(spec["weights"]):
                raise FileNotFoundError(f"Missing weights: {spec['weights']}")

            # Free old weights cleanly on 4 GB GPUs
            if self.model is not None:
                del self.model
                self.model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if model_name == "osnet_ain_x1_0":
                model = self._build_osnet_ain(spec["weights"])
            elif model_name == "transreid_ssl_vit_base_ics":
                model = self._build_transreid_ssl(spec["weights"], spec["cfg_file"])
            else:
                raise ValueError(f"Unhandled model: {model_name}")

            model.eval().to(self.device)
            self.model = model
            self.model_name = model_name
            self.dim = spec["dim"]
            self.transform = T.Compose(
                [
                    T.Resize(spec["size"]),
                    T.ToTensor(),
                    T.Normalize(mean=spec["mean"], std=spec["std"]),
                ]
            )

    def _build_osnet_ain(self, weights_path: str):
        mod_path = os.path.join(TORCHREID_MODELS_DIR, "osnet_ain.py")
        spec = importlib.util.spec_from_file_location("torchreid_osnet_ain_live", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.osnet_ain_x1_0(num_classes=1041, pretrained=False, loss="softmax")

        raw = torch.load(weights_path, map_location="cpu")
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        md = model.state_dict()
        matched = {}
        for k, v in sd.items():
            ck = k[7:] if k.startswith("module.") else k
            if ck in md and md[ck].size() == v.size():
                matched[ck] = v
        md.update(matched)
        model.load_state_dict(md)
        return model

    def _build_transreid_ssl(self, weights_path: str, cfg_path: str):
        _ensure_torch_six()
        # Ensure TransReID-SSL modules resolve ahead of any conflicting repo
        if TRANSREID_SSL_DIR in sys.path:
            sys.path.remove(TRANSREID_SSL_DIR)
        sys.path.insert(0, TRANSREID_SSL_DIR)

        from yacs.config import CfgNode as CN

        # Import fresh config & make_model
        from config.defaults import _C
        from model.make_model import make_model

        cfg = _C.clone()
        with open(cfg_path, "r", encoding="utf-8") as f:
            file_cfg = CN.load_cfg(f)
        for k in [key for key, val in list(file_cfg.items()) if val is None]:
            del file_cfg[k]
        cfg.merge_from_other_cfg(file_cfg)
        cfg.merge_from_list(
            ["MODEL.PRETRAIN_CHOICE", "none", "TEST.WEIGHT", weights_path]
        )
        cfg.freeze()

        model = make_model(cfg, num_class=1041, camera_num=15, view_num=1)
        raw = torch.load(weights_path, map_location="cpu")
        if isinstance(raw, dict):
            raw = raw.get("state_dict", raw.get("model", raw))
        md = model.state_dict()
        matched = {}
        for k, v in raw.items():
            ck = k[7:] if k.startswith("module.") else k
            if ck in md and md[ck].size() == v.size():
                matched[ck] = v
        md.update(matched)
        model.load_state_dict(md)
        return model

    def extract_crops(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        """Extract L2-normalized [N, D] embeddings from a list of BGR person crops."""
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)

        with self._lock:
            tensors = []
            for crop in crops_bgr:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                tensors.append(self.transform(pil_img))
            batch = torch.stack(tensors, dim=0).to(self.device, non_blocking=True)

            with torch.inference_mode():
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = self._forward(batch)
                else:
                    feats = self._forward(batch)
                if isinstance(feats, (tuple, list)):
                    feats = feats[0]
                arr = feats.float().cpu().numpy()
            return _l2_normalize(arr)

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self.model_name == "transreid_ssl_vit_base_ics":
            return self.model(batch)
        return self.model(batch)

    def extract_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Extract single L2-normalized [D] embedding from uploaded JPEG/PNG bytes."""
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = np.array(im.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return self.extract_crops([bgr])[0]
