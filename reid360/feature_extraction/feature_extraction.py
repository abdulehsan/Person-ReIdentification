import os, glob, csv
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import sys

sys.path.append(r"D:\Abdullah Files\Programmming\FYP\Repos\CLIP-ReID")
from config import cfg
from model.make_model_clipreid import make_model

cfg.merge_from_file(r"D:\Abdullah Files\Programmming\FYP\Repos\CLIP-ReID\configs\person\vit_clipreid.yml")
cfg.merge_from_list([
    "DATASETS.NAMES", "msmt17",
    "TEST.WEIGHT", r"D:\Abdullah Files\Programmming\FYP\weights\MSMT17_clipreid_ViT-B-16_60.pth",
])
cfg.freeze()

model = make_model(cfg, num_class=1041, camera_num=15, view_num=1)
model.load_param(cfg.TEST.WEIGHT)
model.eval().cuda()

transform = T.Compose([
    T.Resize(cfg.INPUT.SIZE_TEST),
    T.ToTensor(),
    T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
])

DATASET_ROOT = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Uncontrolled"
OUTPUT_DIR = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_metadata(path):
    parts = path.split(os.sep)
    return parts[-3].replace("Subject", ""), parts[-2].replace("Camera", ""), os.path.splitext(parts[-1])[0].split("-")[-1]

image_paths = glob.glob(os.path.join(DATASET_ROOT, "Subject*", "Camera*", "*.jpeg"))
print(f"Found {len(image_paths)} images")

embeddings, metadata = [], []
with torch.no_grad():
    for path in tqdm(image_paths):
        img = Image.open(path).convert("RGB")
        x = transform(img).unsqueeze(0).cuda()
        feat = model(x, cam_label=None, view_label=None)
        embeddings.append(feat.cpu().numpy().flatten())
        metadata.append(parse_metadata(path))

embeddings = np.array(embeddings, dtype=np.float32)
np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), embeddings)
with open(os.path.join(OUTPUT_DIR, "metadata.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subject_id", "camera_id", "frame_id"])
    w.writerows(metadata)

print(f"Saved {embeddings.shape}")