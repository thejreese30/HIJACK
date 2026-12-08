"""Linear CKA between frozen backbones on the same protein residues.

Answers "do two frozen stacks compute the same function on protein input" without
training anything. Everything here is a forward pass.

    python src/analysis/cka.py --proteins 64
    python src/analysis/cka.py --native --arms dino_pretrained minilm_pretrained

Read the numbers against the reference pairs the script prints, not against 1.0:
CKA runs high between any two deep stacks, so dino_pretrained vs dino_shuffled is
the scale for "these weights differ", and input vs dino_pretrained is the scale for
"this stack changed something".
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from hijack import DinoProteinEncoder, VenusXDataset, build_dino_backbone  # noqa: E402
from hijack_miniLM import MiniLMProteinEncoder, build_minilm_backbone  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#each arm is (backbone directory, backbone_init, position_encoding)
ARMS = {
    "input":             (None, None, None),
    "dino_pretrained":   ("dinov2-small", "pretrained", "dino2d"),
    "dino_shuffled":     ("dinov2-small", "shuffled", "dino2d"),
    "dino_spectrum":     ("dinov2-small", "spectrum", "dino2d"),
    "dino_random":       ("dinov2-small", "random", "dino2d"),
    "minilm_pretrained": ("MiniLM-L12-H384-uncased", "pretrained", "miniLM1d"),
    "minilm_shuffled":   ("MiniLM-L12-H384-uncased", "shuffled", "miniLM1d"),
}


def linear_cka(first, second) :
    #compare how each stack relates inputs to each other, so a different basis does not matter
    first = first - first.mean(dim = 0, keepdim = True)
    second = second - second.mean(dim = 0, keepdim = True)
    #the d x d form avoids ever building the n x n similarity matrices
    cross = (first.T @ second).norm() ** 2
    return (cross / ((first.T @ first).norm() * (second.T @ second).norm())).item()


def build_arm(name, device, shared_embeddings) :
    directory, init, position_encoding = ARMS[name]
    if directory is None :
        #no_backbone returns the residue plus position embeddings untouched by any block
        backbone = build_dino_backbone(PROJECT_ROOT / "models/dinov2-small", "pretrained", 0)
        encoder = DinoProteinEncoder(backbone, position_encoding = "dino2d", no_backbone = True,
                                     patch_stats = load_patch_stats())
    elif name.startswith("dino") :
        backbone = build_dino_backbone(PROJECT_ROOT / "models" / directory, init, 3407)
        encoder = DinoProteinEncoder(backbone, position_encoding = position_encoding,
                                     patch_stats = load_patch_stats())
    else :
        backbone = build_minilm_backbone(PROJECT_ROOT / "models" / directory, init, 3407)
        encoder = MiniLMProteinEncoder(backbone, position_encoding = position_encoding)
    if shared_embeddings is not None :
        #force one input representation so the only difference left is the frozen stack
        with torch.no_grad() :
            encoder.residue_embedding.weight.copy_(shared_embeddings["residue"])
            encoder.position_embedding.weight.copy_(shared_embeddings["position"])
    return encoder.to(device).eval()


def load_patch_stats() :
    return torch.load(PROJECT_ROOT / "models/dinov2-small/patch_stats.pt", weights_only = True)


@torch.no_grad()
def collect_features(encoder, loader, device, cap) :
    #keep only real residues, since padded positions would inflate every pair
    kept = []
    total = 0
    for batch in loader :
        token_ids = batch["token_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        outputs = encoder(token_ids, mask)
        kept.append(outputs[mask.bool()].float().cpu())
        total += kept[-1].shape[0]
        if total >= cap :
            break
    return torch.cat(kept)[:cap]


def main() :
    parser = argparse.ArgumentParser(description = __doc__,
                                     formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--venus_dataset", default = "VenusX_Res_Dom_X")
    parser.add_argument("--split", default = "valid", choices = ["train", "valid", "test"])
    parser.add_argument("--proteins", type = int, default = 64,
                        help = "proteins to read from the split")
    parser.add_argument("--residues", type = int, default = 40000,
                        help = "cap on residues used, drawn in protein order")
    parser.add_argument("--arms", nargs = "+", default = list(ARMS), choices = list(ARMS))
    parser.add_argument("--native", action = "store_true",
                        help = "let each arm keep its own embeddings instead of sharing one table, "
                               "which measures the configured pipelines rather than the stacks")
    parser.add_argument("--batch_size", type = int, default = 2)
    parser.add_argument("--device", default = "cpu")
    arguments = parser.parse_args()

    dataset = VenusXDataset(
        PROJECT_ROOT / "data/venus_x/scratch" / arguments.venus_dataset / f"{arguments.split}.csv",
        task = "residue", limit = arguments.proteins, subset_seed = 3407,
    )
    loader = DataLoader(dataset, batch_size = arguments.batch_size, shuffle = False,
                        collate_fn = dataset.collate_proteins)

    shared = None
    if not arguments.native :
        reference = build_arm("dino_pretrained", "cpu", None)
        shared = {"residue": reference.residue_embedding.weight.detach().clone(),
                  "position": reference.position_embedding.weight.detach().clone()}

    features = {}
    for name in arguments.arms :
        encoder = build_arm(name, arguments.device, shared)
        features[name] = collect_features(encoder, loader, arguments.device, arguments.residues)
        print(f"{name:18s} residues {features[name].shape[0]:7d}  dim {features[name].shape[1]}")
        del encoder

    names = list(features)
    print(f"\nlinear CKA  ({'shared input embeddings' if shared else 'native per arm'}, "
          f"{features[names[0]].shape[0]} residues)\n")
    print(" " * 18 + "".join(f"{n[:16]:>18s}" for n in names))
    for row in names :
        cells = "".join(f"{linear_cka(features[row], features[column]):18.4f}" for column in names)
        print(f"{row[:16]:18s}{cells}")

    print("\nreference pairs")
    for first, second in (("dino_pretrained", "dino_shuffled"),
                          ("input", "dino_pretrained"),
                          ("dino_pretrained", "minilm_pretrained")) :
        if first in features and second in features :
            print(f"  {first} vs {second}: {linear_cka(features[first], features[second]):.4f}")


if __name__ == "__main__" :
    main()
