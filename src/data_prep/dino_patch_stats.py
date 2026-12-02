import argparse
import io
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/dinov2-small"

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", type=Path,
                    default=ROOT / "data/images/data/test-00000-of-00002.parquet")
parser.add_argument("--count", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

#shuffle since shards can be sorted by class
images = load_dataset("parquet", data_files=str(args.parquet), split="train")
images = images.shuffle(seed=args.seed).select(range(min(args.count, len(images))))

processor = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, local_files_only=True).eval()

tokens = []
with torch.no_grad():
    for example in images:
        image = example["image"]
        if isinstance(image, dict): #undecoded bytes
            image = Image.open(io.BytesIO(image["bytes"]))
        pixels = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        #patch embeddings only, positions get added separately in the encoder
        tokens.append(model.embeddings.patch_embeddings(pixels)[0])

tokens = torch.cat(tokens).double()
torch.save({"mean": tokens.mean(0).float(), "covariance": torch.cov(tokens.T).float(), "images": len(images)},
           MODEL / "patch_stats.pt")
print(f"{len(images)} images, {tokens.shape[0]} patches -> {MODEL / 'patch_stats.pt'}")
print(f"patch token std {tokens.std().item():.4f}, mean norm {tokens.norm(dim=1).mean().item():.3f}")
