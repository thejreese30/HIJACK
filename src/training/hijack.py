import argparse 
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler, random_split
from torch.nn.utils.rnn import pad_sequence

from transformers import AutoModel 
from hijack_miniLM import build_minilm_backbone, MiniLMProteinEncoder
from hijack_esm import build_esm_backbone, esm_token_map, ESMProteinEncoder
from hijack_carp import CARPEncoder
from hijack_mlp import MLPEncoder

from tqdm.auto import tqdm 
from itertools import islice  
import csv 
import math
import random
import numpy as np
from sklearn.metrics import average_precision_score

AA_TO_ID = {
    aa: index
    for index, aa in enumerate("ACDEFGHIKLMNPQRSTVWY", start=1)
}

def masked_dino_layer(layer, hidden, key_mask, attention_callback=None) :
    #we wish to apply the masking for variable length proteins in a batch for each head  
    normalized = layer.norm1(hidden) 

    attention = layer.attention.attention #gets DINOs Q,K,V
    batch, length, _ = normalized.shape  

    def split_heads(projection): # splitting into each attention head to apply the masking at each head
        return projection(normalized).reshape(
            batch, 
            length, 
            attention.num_attention_heads, 
            attention.attention_head_size
        ).transpose(1,2) 

    #reapply attention with mask with shape B,H,L,A this allows us to perform the masking for each sequence at each head
    query, key, value = (split_heads(p) for p in (attention.query, attention.key, attention.value))
    if attention_callback is None:
        attended = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=key_mask,
            dropout_p=0.0 #Frozen
        )
    else:
        #explicit softmax so attention weights can be inspected
        scores = query @ key.transpose(-1, -2) / math.sqrt(attention.attention_head_size)
        probabilities = scores.masked_fill(~key_mask, float("-inf")).softmax(dim=-1)
        attention_callback(probabilities)
        attended = probabilities @ value

    #get back in expected shape B,L,H the shape objectives expect
    attended = attended.transpose(1,2).reshape(batch, length, -1) 
    attended = layer.attention.output(attended, normalized) #apply output projection

    #DINO operations
    hidden = hidden + layer.drop_path(layer.layer_scale1(attended)) 
    hidden = hidden + layer.drop_path(layer.layer_scale2(layer.mlp(layer.norm2(hidden)))) 
    return hidden 


class VenusXDataset(Dataset) : 
    def __init__(self, path, task = "residue", limit = None, max_length = 1022,
                 subset_seed = None) :
        if task not in ("residue", "fragment") : 
            raise ValueError("task must be residue or fragment")  

        self.task = task  
        self.max_length = max_length

        #open csv
        with open(path, newline="") as file:
            if subset_seed is None or limit is None:
                self.records = list(islice(csv.DictReader(file), limit))
            else:
                row_count = sum(1 for _ in csv.DictReader(file))
                selected = set(random.Random(subset_seed).sample(range(row_count), min(limit, row_count)))
                file.seek(0)
                self.records = [row for index, row in enumerate(csv.DictReader(file)) if index in selected]

    def __len__(self): 
        return len(self.records) 

    @staticmethod
    def row_id(row) :
        #interpro sets have uid, bindb has id, epi has only pdb_id
        return row.get("uid") or row.get("id") or row.get("pdb_id") or ""

    def __getitem__(self,index) : 
        #get row with the input index 
        row = self.records[index] 

        #get either full or fragement protein sequence based on the task 
        sequence = (row["seq_full"] if self.task == "residue" else row["seq_fragment"]) 

        #get sequence/frag as a tensor 
        token_ids = torch.tensor([
            AA_TO_ID.get(aa, 21) for aa in sequence
        ], dtype=torch.long) 

        #get labels for residue level or fragment level tasks 
        if self.task == "residue":
            labels = torch.tensor(
                json.loads(row["label"]), dtype=torch.long
            )
            if len(labels) != len(token_ids):
                raise ValueError(f"Sequence/label mismatch: {self.row_id(row)}")
        else:
            labels = torch.tensor(
                int(row["interpro_label"]), dtype=torch.long
            )

        token_ids = token_ids[:self.max_length]
        if self.task == "residue":
            labels = labels[:self.max_length]

        return self.row_id(row), token_ids, labels 

    # collect p
    def collate_proteins(self, batch):
        uids, tokens, labels = zip(*batch)

        token_ids = pad_sequence(
            tokens, batch_first=True, padding_value=0
        )

        if self.task == "residue": 
            #pads the samples in the batch to same length
            labels = pad_sequence(
                labels, batch_first=True, padding_value=-100
            )
        else: 
            #turn each fragment label into a tensor, no need to pad here as task is fragment level
            labels = torch.stack(labels)

        return {
            "uids": uids,
            "token_ids": token_ids,
            "attention_mask": token_ids != 0,
            "labels": labels,
        }



class AlphaFoldDataset(Dataset) :  

    def __init__(self, path, limit = None) : 
        with open(path) as file : 
            self.records = [json.loads(line) for line in islice(file, limit)] 

    def __len__(self) : 
        return len(self.records) 

    def __getitem__(self, index) : 
        uid, residues = next(iter(self.records[index].items()))  

        #create tensor for the protein sequence, 21 is unknnown
        token_ids = torch.tensor([AA_TO_ID.get(residue["amino_acid"], 21) for residue in residues], dtype = torch.long) 

        #pretraining target sample can have some information masked from the original dataset 
        #so we load in the mask for a sequence as well
        ss8 = torch.tensor([
            residue["ss8"] if residue["ss8_mask"] else -100
            for residue in residues
        ], dtype=torch.long) 

        rsa_mask = torch.tensor([
            residue["rsa_mask"] for residue in residues
        ], dtype=torch.bool)

        ca_mask = torch.tensor([
            residue["distance_residue_mask"] for residue in residues
        ], dtype=torch.bool)

        rsa = torch.tensor([
            residue["rsa"] if residue["rsa_mask"] else 0.0
            for residue in residues
        ], dtype=torch.float32)

        ca_xyz = torch.tensor([
            residue["ca_xyz"]
            if residue["distance_residue_mask"]
            else [0.0, 0.0, 0.0]
            for residue in residues
        ], dtype=torch.float32)

        return uid, token_ids, ss8, rsa, ca_xyz, rsa_mask, ca_mask

    def collate_proteins(self, batch):
        uids, tokens, labels, rsa, ca_xyz, rsa_masks, ca_masks = zip(*batch)

        token_ids = pad_sequence(
            tokens, batch_first=True, padding_value=0
        )
        ss8 = pad_sequence(
            labels, batch_first=True, padding_value=-100
        )

        return {
            "uids": uids,
            "token_ids": token_ids,
            "attention_mask": token_ids != 0,
            "ss8": ss8,
            "rsa": pad_sequence(
                rsa, batch_first=True, padding_value=0.0
            ),
            "ca_xyz": pad_sequence(
                ca_xyz, batch_first=True, padding_value=0.0
            ),
            "rsa_mask": pad_sequence(
                rsa_masks, batch_first=True, padding_value=False
            ),
            "ca_mask": pad_sequence(
                ca_masks, batch_first=True, padding_value=False
            ),
        }

    
class MLPAdapter(nn.Module) :  
    #MLP Adapter Network 
    def __init__(self, dim = 384) :  
        super().__init__()
        self.network = nn.Sequential( 
            nn.Linear(dim,dim), 
            nn.GELU(), 
            nn.Linear(dim,dim)
        ) 
    def forward(self, token_ids, attention_mask = None) :
        out = self.network(token_ids)
        return out

class ConvAdapter(nn.Module) :
    #depthwise conv so each channel sees its neighbors without adding a full model
    def __init__(self, dim = 384, kernel = 9) :
        super().__init__()
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding = kernel // 2, groups = dim)

    def forward(self, residues, attention_mask) :
        #zero pads so they don't leak into real residues
        x = (residues * attention_mask.unsqueeze(-1)).transpose(1, 2)
        return self.depthwise(x).transpose(1, 2)

# Other adapter networks/objectives

def sinusoidal_table(length, dim) :
    positions = torch.arange(length, dtype = torch.float32)[:, None]
    frequencies = 10000.0 ** (-torch.arange(0, dim, 2, dtype = torch.float32) / dim)
    angles = positions * frequencies
    table = torch.empty(length, dim)
    table[:, 0::2] = angles.sin()
    table[:, 1::2] = angles[:, :dim // 2].cos()
    return table


def haar_orthogonal(rows, columns, generator) :
    #uniform draw over matrices with orthonormal columns, via sign corrected gaussian qr
    q, r = torch.linalg.qr(torch.randn(rows, columns, generator = generator))
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    return q * signs


#hand back the frozen backbone under one weight condition so gaps can be attributed
#pretrained leaves dino as trained and random throws it away entirely, while the conditions
#in between each break exactly one property and hold everything else fixed
def build_dino_backbone(model_path, init, seed, keep_positions = False) :
    pretrained = AutoModel.from_pretrained(model_path, local_files_only = True)
    if init == "pretrained" :
        return pretrained
    if init == "shuffled" :
        #permute values within each tensor, keep norms and layer scales as pretrained
        generator = torch.Generator().manual_seed(seed)
        keep = ("norm", "layer_scale", "mask_token", "patch_embeddings")
        with torch.no_grad() :
            for name, parameter in pretrained.named_parameters() :
                if any(key in name for key in keep) :
                    continue
                flat = parameter.flatten()
                permutation = torch.randperm(flat.numel(), generator = generator)
                #draw the permutation anyway so the weight shuffle matches the default shuffled arm
                if keep_positions and "position_embeddings" in name :
                    continue
                parameter.copy_(flat[permutation].view_as(parameter))
        return pretrained
    if init == "spectrum" :
        #a weight matrix does two separable jobs: it picks which input directions to listen to,
        #and it sets how loudly each one gets amplified, and shuffling wrecks both at once
        #so here we keep the loudness profile exactly as trained and aim it at random directions
        #if this still scores like pretrained then the loudness carried the transfer,
        #and if it falls to shuffled then the learned directions did
        generator = torch.Generator().manual_seed(seed)
        orthogonal_generator = torch.Generator().manual_seed(seed + 1)
        keep = ("norm", "layer_scale", "mask_token", "patch_embeddings")
        with torch.no_grad() :
            for name, parameter in pretrained.named_parameters() :
                if any(key in name for key in keep) :
                    continue
                flat = parameter.flatten()
                permutation = torch.randperm(flat.numel(), generator = generator)
                #keep drawing in the shuffled arm's order so this differs from it in one way only
                if parameter.ndim != 2 :
                    #vectors have no spectrum to hold onto, so match the shuffled arm here
                    parameter.copy_(flat[permutation].view_as(parameter))
                    continue
                values = torch.linalg.svdvals(parameter)
                left = haar_orthogonal(parameter.shape[0], values.numel(), orthogonal_generator)
                right = haar_orthogonal(parameter.shape[1], values.numel(), orthogonal_generator)
                parameter.copy_(left * values @ right.T)
        return pretrained
    #fork so the backbone draw doesn't shift the rng for embeddings and head
    with torch.random.fork_rng(devices = []) :
        torch.manual_seed(seed)
        backbone = AutoModel.from_config(pretrained.config)
    if init == "random_ls" :
        #random weights but pretrained layer scales and norms
        source = dict(pretrained.named_parameters())
        with torch.no_grad() :
            for name, parameter in backbone.named_parameters() :
                if "norm" in name or "layer_scale" in name :
                    parameter.copy_(source[name])
    return backbone


class TinyTransformerEncoder(nn.Module) :
    #small trainable context mixer baseline
    def __init__(self, dim = 56, layers = 2, heads = 4, max_length = 1022, encoder_dropout = 0.0) :
        super().__init__()
        self.output_dim = dim
        self.residue_embedding = nn.Embedding(22, dim, padding_idx = 0)
        self.register_buffer("positions", sinusoidal_table(max_length, dim), persistent = False)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward = 2 * dim, dropout = 0.1,
                                           batch_first = True, norm_first = True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor = False)
        self.output_dropout = nn.Dropout(encoder_dropout)

    def forward(self, token_ids, attention_mask) :
        x = self.residue_embedding(token_ids) + self.positions[:token_ids.shape[1]]
        return self.output_dropout(self.encoder(x, src_key_padding_mask = ~attention_mask))


class AttentionStats :
    #per layer and head averages over proteins
    #entropy: 1 uniform, 0 focused
    #distance_ratio: 1 position blind, below 1 local
    #cls_mass: share of attention spent on cls
    def __init__(self, layers, heads) :
        self.sums = {k: torch.zeros(layers, heads, dtype = torch.float64)
                     for k in ("entropy", "distance_ratio", "cls_mass")}
        self.proteins = 0

    def __call__(self, layer, probabilities, valid) :
        p = probabilities[:, :, 1:, :].double() #residue queries only
        query_valid = valid[:, None, 1:].double()
        n = valid[:, 1:].sum(dim = 1).double() #residues per protein

        def average(values) :
            return (values * query_valid).sum(dim = -1) / n[:, None]

        entropy = -(p * p.clamp_min(1e-12).log()).sum(dim = -1) / (n + 1).log()[:, None, None]
        residue_p = p[..., 1:]
        index = torch.arange(residue_p.shape[-1], device = p.device, dtype = torch.float64)
        distance = (index[:, None] - index[None, :]).abs()
        mean_distance = (residue_p * distance).sum(dim = -1) / residue_p.sum(dim = -1).clamp_min(1e-12)
        uniform = ((n ** 2 - 1) / (3 * n))[:, None, None] #mean |i-j| if attention were uniform
        self.sums["entropy"][layer] += average(entropy).sum(dim = 0).cpu()
        self.sums["distance_ratio"][layer] += average(mean_distance / uniform).sum(dim = 0).cpu()
        self.sums["cls_mass"][layer] += average(p[..., 0]).sum(dim = 0).cpu()
        if layer == 0 :
            self.proteins += p.shape[0]

    def summary(self) :
        return {"proteins": self.proteins,
                **{k: (v / self.proteins).tolist() for k, v in self.sums.items()}}

class DinoProteinEncoder(nn.Module) :  
    # adapter wrapper for the dino_v2 backbone
    def __init__(self, backbone, max_length = 1022, adapter = None, adapter_kernel = 9,
                 encoder_dropout = 0.0, position_encoding = "learned", no_backbone = False,
                 patch_stats = None, exit_layer = None) :
        # take in the frozen backbone and max protein arguments
        super().__init__()
        self.backbone = None if no_backbone else backbone
        dim = backbone.config.hidden_size
        self.output_dim = dim
        self.exit_layer = exit_layer #none runs every block
        self.output_dropout = nn.Dropout(p = encoder_dropout)

        self.input_adapter = None
        if adapter :
            if adapter == "mlp" :
                self.input_adapter = MLPAdapter(dim = dim)
            elif adapter == "conv" :
                self.input_adapter = ConvAdapter(dim = dim, kernel = adapter_kernel)


        #embedding for a single residue is 1 of 22 AA tokens, each with dim of the frozen backbone (this is key for self attention) 
        # 22 AA x backbone_dim
        self.residue_embedding = nn.Embedding(22, dim, padding_idx = 0)  
        #same for positions, since we inject position information into residue embeddings  
        # AA len x backbone_dim each index has token of backbone dim length 
        self.position_embedding = nn.Embedding(max_length, dim) 

        # initializing embedding layers to random weights 
        nn.init.normal_(self.residue_embedding.weight, std = 0.02) 
        nn.init.normal_(self.position_embedding.weight, std = 0.02)

        if patch_stats is not None :
            #draw residue tokens from the distribution of dino image patches
            covariance = patch_stats["covariance"] + 1e-5 * torch.eye(dim)
            distribution = torch.distributions.MultivariateNormal(patch_stats["mean"], covariance_matrix = covariance)
            with torch.no_grad() :
                self.residue_embedding.weight[1:] = distribution.sample((21,))

        if position_encoding in ("sinusoidal", "dino2d") :
            if position_encoding == "sinusoidal" :
                table = sinusoidal_table(max_length, dim)
                #match the initial scale of the learned position embeddings
                table *= 0.02 / table.std(unbiased = False)
            else :
                #snake residues across dino's 37x37 patch grid so neighbors stay adjacent
                grid = backbone.config.image_size // backbone.config.patch_size
                index = torch.arange(max_length)
                row, col = index // grid, index % grid
                col = torch.where(row % 2 == 0, col, grid - 1 - col) #odd rows run right to left
                table = backbone.embeddings.position_embeddings[0, 1:].detach()[row * grid + col] #skip cls position
            with torch.no_grad():
                self.position_embedding.weight.copy_(table)
            self.position_embedding.weight.requires_grad_(False)

        #use no grad to reset padding token (first one in embedding layer) to 0 
        with torch.no_grad(): 
            self.residue_embedding.weight[0].zero_() 

    def forward(self, token_ids, attention_mask, attention_callback = None) :
        length = token_ids.shape[1]
        if length > self.position_embedding.num_embeddings:
            raise ValueError("Sequence exceeds the configured maximum length")
        #initialize positions vector
        positions = torch.arange(length, device = token_ids.device)  


        residues = self.residue_embedding(token_ids)
        if self.input_adapter is not None:
            residues = residues + self.input_adapter(residues, attention_mask)
        residues = residues + self.position_embedding(positions)
        if self.backbone is None:
            return self.output_dropout(residues)

        #below is a token we put at the front of the sequence to attend over all residues 
        #we need this because DINO_v2 
        cls = ( 
            self.backbone.embeddings.cls_token + self.backbone.embeddings.position_embeddings[:,:1]
        )  
        cls = cls.expand(token_ids.shape[0], -1, -1)
        inputs = torch.cat([cls, residues], dim = 1) #concat cls to front of each sequence


        valid = attention_mask.to(device=inputs.device, dtype=torch.bool)

        # create CLS tokens to add to mask
        cls_valid = torch.ones(
            inputs.shape[0], 1, dtype=torch.bool, device=inputs.device
        ) 

        #add CLS token to each sequence shape is no B, L + 1, ...
        valid = torch.cat([cls_valid, valid], dim=1)

        # broadcast across heads and query positions.
        key_mask = valid[:, None, None, :]  # [batch, 1, 1, length + 1]

        self.backbone.eval()
        outputs = inputs 

        #recompute attention with mask for each layer
        for index, layer in enumerate(self.backbone.encoder.layer[:self.exit_layer]):
            callback = None if attention_callback is None else (
                lambda probabilities, i = index: attention_callback(i, probabilities, valid))
            outputs = masked_dino_layer(layer, outputs, key_mask, callback)

        outputs = self.backbone.layernorm(outputs)[:, 1:]

        # Clear padded outputs for convenience; losses still need masks.
        return self.output_dropout(outputs)

def ss8_loss(logits, targets):
    # logits:  [B, L, 8], float
    # targets: [B, L], long; -100 means ignore  
    if not (targets != -100).any():
        return logits.sum() * 0.0
    flat_logits = logits.reshape(-1,8) # reshape for prediction 
    flat_targets = targets.reshape(-1)   
    out = F.cross_entropy(flat_logits, flat_targets) 
    return out



def rsa_loss(predictions, targets, mask): #mask needs to be RSA mask
    # predictions: [B, L, 1], float
    # targets:     [B, L], float
    # mask:        [B, L], bool   

    if not mask.any():
        return predictions.sum() * 0.0
    predictions = predictions.squeeze(-1) 
    mask_predictions = predictions[mask]  
    mask_targets = targets[mask]  

    out = F.mse_loss(mask_predictions, mask_targets) 
    return out 


def coordinate_loss(predictions, targets, mask):
    # predictions: [B, L, 3], float
    # targets:     [B, L, 3], float
    # mask:        [B, L], bool 
    losses = []

    for predicted, target, valid in zip(predictions, targets, mask):
        if valid.sum() < 3: #need 3 valid coordinates x,y,z
            continue

        #centering
        predicted = predicted[valid]
        target = target[valid]
        predicted = predicted - predicted.mean(dim=0, keepdim=True)
        target = target - target.mean(dim=0, keepdim=True)

        # using kabasch alignment algorithm
        with torch.no_grad():
            covariance = predicted.T @ target
            u, _, vh = torch.linalg.svd(covariance)
            if torch.linalg.det(u @ vh) < 0:
                u[:, -1] *= -1
            rotation = u @ vh

        aligned = predicted @ rotation
        losses.append(F.mse_loss(aligned, target))

    if not losses:
        return predictions.sum() * 0.0

    return torch.stack(losses).mean()


def residue_loss(logits, targets, focal_gamma=0.0):
    # logits:  [B, L, 2], float
    # targets: [B, L], long; -100 means ignore  
    valid = targets != -100
    if not valid.any():
        return logits.sum() * 0.0
    if focal_gamma:
        ce = F.cross_entropy(logits[valid], targets[valid], reduction="none")
        p_true = (-ce).exp()
        return ((1.0 - p_true).pow(focal_gamma) * ce).mean()
    flat_logits = logits.reshape(-1,2) # reshape for prediction 
    flat_targets = targets.reshape(-1)   
    out = F.cross_entropy(flat_logits, flat_targets) 
    return out

def fragment_loss(logits, targets):
    # logits:  [B, C], float; C = 10640
    # targets: [B], long 
    out = F.cross_entropy(logits, targets) 
    return out


def batch_objectives(encoder, heads, batch, task, focal_gamma=0.0):
    representations = encoder(batch["token_ids"], batch["attention_mask"])
    if task == "pretrain":
        predictions = {name: head(representations) for name, head in heads.items()}
        losses = {
            "ss8": ss8_loss(predictions["ss8"], batch["ss8"]),
            "rsa": rsa_loss(predictions["rsa"], batch["rsa"], batch["rsa_mask"]),
            "ca_xyz": coordinate_loss(predictions["ca_xyz"], batch["ca_xyz"], batch["ca_mask"]),
        }
        counts = {
            "ss8": int((batch["ss8"] != -100).sum()),
            "rsa": int(batch["rsa_mask"].sum()),
            "ca_xyz": int((batch["ca_mask"].sum(dim=1) >= 3).sum()),
        }
    else:
        if task == "fragment":
            mask = batch["attention_mask"].unsqueeze(-1)
            representations = (representations * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        predictions = {task: heads[task](representations)}
        if task == "residue":
            losses = {task: residue_loss(predictions[task], batch["labels"], focal_gamma)}
        else:
            losses = {task: fragment_loss(predictions[task], batch["labels"])}
        counts = {task: int((batch["labels"] != -100).sum())}
    return predictions, losses, counts


def train(
    encoder, heads, train_loader, valid_loader, task, device, epochs, lr,
    output_dir, loss_weights, scheduler_name="none", min_lr=0.0,
    training_family_ids=None, checkpoint_config=None, resume_checkpoint=None, threshold=0.5,
    focal_gamma=0.0,
):
    encoder.to(device)
    heads.to(device)
    parameters = [p for module in (encoder, heads) for p in module.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in parameters):,}")
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    scheduler = None
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    weights = loss_weights if task == "pretrain" else {task: 1.0}
    selection_metric = {"pretrain": "loss", "residue": "aupr", "fragment": "accuracy"}[task]
    best_score = float("inf") if task == "pretrain" else -float("inf")
    start_epoch = 0
    if resume_checkpoint is not None:
        if scheduler is not None and epochs != resume_checkpoint["config"]["epochs"]:
            raise ValueError("Cosine resume requires the original --epochs total")
        encoder.load_state_dict(resume_checkpoint["encoder_state_dict"])
        heads.load_state_dict(resume_checkpoint["heads_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_epoch = resume_checkpoint["epoch"]
        best_score = resume_checkpoint["best_score"]
        torch.set_rng_state(resume_checkpoint["rng_state"])
        if str(device).startswith("cuda") and resume_checkpoint["cuda_rng_state"]:
            torch.cuda.set_rng_state_all(resume_checkpoint["cuda_rng_state"])
    if start_epoch >= epochs:
        raise ValueError(f"Checkpoint completed {start_epoch} epochs; --epochs is the total, not additional epochs")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, epochs):
        encoder.train()
        heads.train()
        updates, total = 0, 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in progress:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            _, losses, counts = batch_objectives(
                encoder, heads, batch, task, focal_gamma=focal_gamma,
            )
            if not any(counts[name] and weights[name] > 0 for name in counts):
                continue
            loss = sum(weights[name] * value for name, value in losses.items())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
            total += loss.item()
            progress.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])
        if not updates:
            raise ValueError("No training batches contained usable targets")

        metrics = evaluate(
            encoder, heads, valid_loader, task, device, training_family_ids, loss_weights,
            threshold=threshold,
        )
        score = metrics[selection_metric]
        improved = score < best_score if task == "pretrain" else score > best_score
        if improved:
            best_score = score
        if scheduler is not None:
            scheduler.step()
        checkpoint = {
            "epoch": epoch + 1, "task": task, "config": checkpoint_config or {},
            "encoder_state_dict": encoder.state_dict(), "heads_state_dict": heads.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_score": best_score, "selection_metric": selection_metric, "metrics": metrics,
            "training_family_ids": sorted(training_family_ids or []),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else [],
        }
        for name in (["best.pt", "latest.pt"] if improved else ["latest.pt"]):
            path = output_dir / name
            temporary = path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        record = {"epoch": epoch + 1, "train_loss_batch_mean": total / updates, "validation": metrics}
        with (output_dir / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False))
    return metrics


@torch.no_grad()
def evaluate(encoder, heads, loader, task, device, training_family_ids=None, loss_weights=None, threshold=0.5):
    encoder.to(device).eval()
    heads.to(device).eval()
    weights = (loss_weights or {"ss8": 1.0, "rsa": 1.0, "ca_xyz": 1.0}) if task == "pretrain" else {task: 1.0}
    totals, counts = {}, {}
    correct, rsa_absolute = 0, 0.0
    targets, guesses, probabilities = [], [], []

    for batch in tqdm(loader, desc="Evaluate", leave=False):
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        predictions, losses, batch_counts = batch_objectives(encoder, heads, batch, task)
        for name, loss in losses.items():
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite {name} evaluation loss")
            totals[name] = totals.get(name, 0.0) + loss.item() * batch_counts[name]
            counts[name] = counts.get(name, 0) + batch_counts[name]
        if task == "pretrain":
            valid = batch["ss8"] != -100
            correct += int((predictions["ss8"].argmax(dim=-1)[valid] == batch["ss8"][valid]).sum())
            valid = batch["rsa_mask"]
            rsa_absolute += (predictions["rsa"].squeeze(-1)[valid] - batch["rsa"][valid]).abs().sum().item()
        else:
            valid = batch["labels"] != -100
            logits = predictions[task][valid]
            if task == "residue":
                probability = logits.softmax(dim=-1)[:, 1]
                guess = (probability > threshold).long()
                probabilities.append(probability.cpu().numpy())
            else:
                guess = logits.argmax(dim=-1)
            dtype = np.int8 if task == "residue" else np.int64
            targets.append(batch["labels"][valid].cpu().numpy().astype(dtype))
            guesses.append(guess.cpu().numpy().astype(dtype))

    if not any(counts.get(name, 0) and weight > 0 for name, weight in weights.items()):
        raise ValueError("Evaluation contains no valid targets for the enabled objectives")
    metrics = {"loss": sum(weights[name] * totals[name] / count for name, count in counts.items() if count)}
    if task == "pretrain":
        metrics.update({f"{name}_loss": totals[name] / count if count else None for name, count in counts.items()})
        metrics["valid_counts"] = counts
        metrics["ss8_accuracy"] = correct / counts["ss8"] if counts["ss8"] else None
        metrics["rsa_mae"] = rsa_absolute / counts["rsa"] if counts["rsa"] else None
        return metrics

    def summarize(truth, predicted, scores=None):
        if not len(truth):
            return {"count": 0}
        classes = max(2, int(max(truth.max(), predicted.max())) + 1)
        support = np.bincount(truth, minlength=classes).astype(float)
        assigned = np.bincount(predicted, minlength=classes).astype(float)
        tp = np.bincount(truth[truth == predicted], minlength=classes).astype(float)
        active = support + assigned > 0
        precision = np.divide(tp, assigned, out=np.zeros(classes), where=assigned > 0)
        recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
        f1 = np.divide(2 * tp, support + assigned, out=np.zeros(classes), where=active)
        count = len(truth)
        denominator = math.sqrt(max(0.0, (count ** 2 - assigned @ assigned) * (count ** 2 - support @ support)))
        result = {
            "count": count, "accuracy": float(tp.sum() / count),
            "precision": float(precision[active].mean()), "recall": float(recall[active].mean()),
            "macro_f1": float(f1[active].mean()),
            "mcc": float((tp.sum() * count - support @ assigned) / denominator) if denominator else 0.0,
        }
        if scores is not None:
            result.update({
                "aupr": float(average_precision_score(truth, scores)) if support[1] else 0.0,
                "precision_1": float(precision[1]), "recall_1": float(recall[1]), "f1_1": float(f1[1]),
                "classwise_f1_0": float(f1[0]), "classwise_f1_1": float(f1[1]),
            })
        else:
            result["f1"] = result["macro_f1"]
        return result

    truth, predicted = np.concatenate(targets), np.concatenate(guesses)
    scores = np.concatenate(probabilities) if probabilities else None
    metrics.update(summarize(truth, predicted, scores))
    if task == "residue":
        metrics["threshold"] = threshold
    if task == "fragment" and training_family_ids is not None:
        selected = np.isin(truth, list(training_family_ids))
        metrics["seen_families"] = summarize(truth[selected], predicted[selected])
        metrics["unseen_family_count"] = int((~selected).sum())
    return metrics


def make_venus_heads(task, embedding_dim, num_classes, residue_head_hidden):
    if task == "residue" and residue_head_hidden > 0:
        head = nn.Sequential(
            nn.Linear(embedding_dim, residue_head_hidden),
            nn.ReLU(),
            nn.Linear(residue_head_hidden, num_classes),
        )
    else:
        head = nn.Linear(embedding_dim, num_classes)
    return nn.ModuleDict({task: head})


if __name__ == "__main__" :  

    parser = argparse.ArgumentParser() 
    parser.add_argument( "--backbone", 
                        default = "dinov2-small", 
                        choices = ["dinov2-small", "tiny_transformer", "minilm", "esm2_t30_150M_UR50D", "carp_cnn", "mlp"],
                        help = "put base model of choice in models/ and give name of file in this argument"
                        )
    parser.add_argument("--backbone_init", choices=["pretrained", "random", "shuffled", "random_ls", "spectrum"],
                        default="pretrained",
                        help="shuffled permutes weights within tensors, random_ls is random with pretrained layer scales and norms")
    parser.add_argument("--shuffle_keep_positions", action="store_true",
                        help="With --backbone_init shuffled, leave dino's position embeddings unshuffled")
    parser.add_argument("--no_backbone", action="store_true",
                        help="Pass residue and position embeddings directly to the head")
    parser.add_argument("--adapter",
                        choices = ["mlp", "conv"],
                        help = "Enable an input adapter"
                       )
    parser.add_argument("--adapter_kernel", type=int, default=9,
                        help="Conv adapter kernel size (odd)")
    parser.add_argument("--train_layernorm", action="store_true",
                        help="Unfreeze dino layernorm weights and biases")
    parser.add_argument("--freeze_encoder", action="store_true",
                        help="Train mode: freeze every encoder weight so only the head trains")
    parser.add_argument("--embedding_init", choices=["normal", "patch_stats", "word_stats"], default="normal",
                        help="patch_stats samples residue tokens from models/<backbone>/patch_stats.pt;" \
                        "word_stats does the same from models/minilm/word_stats.pt")
    parser.add_argument("--exit_layer", type=int, default=None,
                        help="Stop after this many dino blocks (default: all)")
    parser.add_argument("--tiny_dim", type=int, default=56)
    parser.add_argument("--tiny_layers", type=int, default=2)
    parser.add_argument("--mlp_window_size", type=int, default=15, help="Odd window size for the MLP encoder. Set to 1 for pointwise encoder. Set to > 1 for windowed encoder.")
    parser.add_argument("--dump_attention", type=int, default=0,
                        help="Eval mode: attention stats over this many proteins (use --batch_size 1)")
    parser.add_argument("--data_seed", type=int, default=3407,
                        help="Seed for train/valid/test row selection; --seed controls init and batch order")
    parser.add_argument("--valid_limit", type=int, default=None,
                        help="Maximum number of validation rows, sampled with --data_seed")
    parser.add_argument("--mode", 
                        type = str,  
                        default = "train",
                        choices = ["pretrain", "train", "eval"],
                        help = "Pretrain mode or train mode" 
                       ) 
    parser.add_argument("--limit",  
                        type=int, 
                        default=None,
                        help = "Maximum number of proteins" 
                       )  
    parser.add_argument("--batch_size",  
                        type=int, 
                        default=16,
                        help = "Batch size " 
                       )  
    parser.add_argument(
        "--venus_dataset",
        default="VenusX_Res_Dom_X",
        #validated against data/venus_x/scratch after parsing, not a fixed list
        help="VENUS-X dataset directory name under data/venus_x/scratch",
    ) 
    parser.add_argument("--checkpoint", type=Path) 
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Positive probability threshold for residue metrics")
    parser.add_argument("--eval_split", choices=["valid", "test"], default="test",
                        help="VENUS-X split to score in eval mode")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--encoder_dropout", type=float,
                        help="Dropout on encoder outputs (default: 0.0)")
    parser.add_argument("--position_encoding", choices=["learned", "sinusoidal", "dino2d", "miniLM1d"],
                        default="learned", help="Positional embeddings for a fresh encoder")
    parser.add_argument("--family_balanced_sampling", action="store_true",
                        help="Sample VENUS-X training rows by inverse square-root family count")
    parser.add_argument("--train_subset", choices=["first", "random"], default="first",
                        help="How --limit selects VENUS-X training rows")
    parser.add_argument("--residue_head_hidden", type=int, default=0,
                        help="Residue head hidden width (0 uses a linear head)")
    parser.add_argument("--focal_gamma", type=float, default=0.0,
                        help="Residue focal loss gamma (0 uses cross-entropy)")
    parser.add_argument("--ss8_weight", type=float, default=1.0)
    parser.add_argument("--rsa_weight", type=float, default=1.0)
    parser.add_argument("--ca_weight", type=float, default=1.0)
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    parser.add_argument("--min_lr", type=float, default=0.0)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--valid_fraction", type=float, default=0.1)

    # note: we already excluded venus_x from alpha fold so should be good 

    #args for learning rate and learning rate schedule, optimizer etc. 
    #optionally use a config file for params

    args = parser.parse_args()  
    if args.resume and (args.checkpoint or args.mode == "eval"):
        parser.error("Use --resume for training, or --checkpoint for initialization/evaluation")
    checkpoint = None
    if args.resume or args.checkpoint:
        checkpoint = torch.load(args.resume or args.checkpoint, map_location="cpu", weights_only=True)
        saved_config = checkpoint["config"]
        saved_config.setdefault("encoder_dropout", 0.0)
        saved_config.setdefault("position_encoding", "learned")
        saved_config.setdefault("family_balanced_sampling", False)
        saved_config.setdefault("train_subset", "first")
        saved_config.setdefault("residue_head_hidden", 0)
        saved_config.setdefault("threshold", 0.5)
        saved_config.setdefault("focal_gamma", 0.0)
        saved_config.setdefault("random_backbone", False)
        saved_config.setdefault("no_backbone", False)
        saved_config.set_default("mlp_window_size", parser.get_default("mlp_window_size"))
        if args.resume:
            requested_epochs = args.epochs
            for name, value in saved_config.items():
                if name in vars(args) and name not in ("device", "output_dir", "resume", "checkpoint"):
                    setattr(args, name, value)
            args.epochs = requested_epochs if requested_epochs is not None else saved_config["epochs"]
        else:
            for name in ("backbone", "adapter", "adapter_kernel", "position_encoding", "backbone_init",
                         "no_backbone", "train_layernorm", "exit_layer", "tiny_dim", "tiny_layers", "mlp_window_size"):
                setattr(args, name, saved_config[name])
            if args.encoder_dropout is None or args.mode == "eval":
                args.encoder_dropout = saved_config["encoder_dropout"]
            if args.mode == "eval":
                args.venus_dataset = saved_config["venus_dataset"]
                for name in ("ss8_weight", "rsa_weight", "ca_weight", "residue_head_hidden"):
                    setattr(args, name, saved_config[name])
    args.epochs = args.epochs if args.epochs is not None else 10
    if args.encoder_dropout is None:
        args.encoder_dropout = 0.0
    if not 0 <= args.encoder_dropout < 1:
        parser.error("--encoder_dropout must be in [0, 1)")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than 0")
    if args.batch_size <= 0:
        parser.error("--batch_size must be greater than 0")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.residue_head_hidden < 0:
        parser.error("--residue_head_hidden must be nonnegative")
    if not math.isfinite(args.focal_gamma) or args.focal_gamma < 0:
        parser.error("--focal_gamma must be finite and nonnegative")
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("--checkpoint is required when --mode eval is selected")
    if args.epochs <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--epochs and --lr must be positive")
    if not math.isfinite(args.min_lr) or not 0 <= args.min_lr <= args.lr:
        parser.error("--min_lr must be between 0 and --lr")
    if not 0 < args.valid_fraction < 1:
        parser.error("--valid_fraction must be between 0 and 1")
    loss_weights = {"ss8": args.ss8_weight, "rsa": args.rsa_weight, "ca_xyz": args.ca_weight}
    if any(not math.isfinite(weight) or weight < 0 for weight in loss_weights.values()) or not any(loss_weights.values()):
        parser.error("Loss weights must be nonnegative, finite, and at least one must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu")
    frozen_only = (args.backbone_init != "pretrained" or args.train_layernorm or args.adapter
                 or args.embedding_init != "normal" or args.exit_layer or args.no_backbone
                 or args.position_encoding in ("dino2d", "miniLM1d") or args.dump_attention)
    if args.backbone == "mlp" and (args.mlp_window_size < 1 or args.mlp_window_size % 2 == 0):
        parser.error("--mlp_window_size must be set to a positive odd value.")
    if args.backbone in ("carp_cnn", "mlp"):
        if args.backbone_init != "random":
            parser.error(f"--backbone {args.backbone} requires random initialization: --backbone init random")
        
        if (
            args.adapter != parser.get_default("adapter") or args.train_layernorm
            or args.embedding_init != parser.get_default("embedding_init")
            or args.exit_layer != parser.get_default("exit_layer") or args.no_backbone
            or args.dump_attention != parser.get_default("dump_attention")
            or args.position_encoding != parser.get_default("position_encoding")
        ):
            parser.error(
                f"{args.backbone}: --adapter, --train_layernorm, nondefault --embedding init, "
                "nondefault --position_encoding, --exit_layer, --no_backbone, and "
                "--dump_attention aren't supported."
            )
    elif args.backbone not in ("dinov2-small", "minilm", "esm2_t30_150M_UR50D") and frozen_only:
        parser.error("Backbone init, interface, exit layer and attention options require "
                     "--backbone dinov2-small or minilm")
        
    if args.position_encoding == "dino2d" and args.backbone != "dinov2-small":
        parser.error("--position_encoding dino2d requires --backbone dinov2-small")
    if args.position_encoding == "miniLM1d" and args.backbone != "minilm":
        parser.error("--position_encoding miniLM1d requires --backbone minilm")
    if args.embedding_init == "patch_stats" and args.backbone != "dinov2-small":
        parser.error("--embedding_init patch_stats requires --backbone dinov2-small")
    if args.embedding_init == "word_stats" and args.backbone != "minilm":
        parser.error("--embedding_init word_stats requires --backbone minilm")

    #esm2 t30 is 30 blocks deep, the other backbones are 12
    layer_budget = 30 if args.backbone.startswith("esm2") else 12
    if args.exit_layer is not None and not 1 <= args.exit_layer <= layer_budget:
        parser.error(f"--exit_layer must be in [1, {layer_budget}]")
    if args.shuffle_keep_positions and args.backbone_init != "shuffled":
        parser.error("--shuffle_keep_positions requires --backbone_init shuffled")
    if args.backbone_init == "spectrum" and args.backbone != "dinov2-small":
        parser.error("--backbone_init spectrum requires --backbone dinov2-small")
    if args.backbone.startswith("esm2"):
        #esm brings its own amino acid vocabulary, rotary positions and no adapter hook
        if args.embedding_init != "normal":
            parser.error("esm uses its own amino acid embeddings; drop --embedding_init")
        if args.position_encoding != "learned":
            parser.error("esm applies rotary positions inside attention; drop --position_encoding")
        if args.adapter:
            parser.error("--adapter is not wired for the esm path")
    if args.freeze_encoder and args.mode != "train":
        parser.error("--freeze_encoder only applies to --mode train")
    if args.adapter_kernel % 2 == 0:
        parser.error("--adapter_kernel must be odd")
    if args.valid_limit is not None and args.valid_limit <= 0:
        parser.error("--valid_limit must be greater than 0")
    project_root = Path(__file__).resolve().parents[2]
    #any downloaded dataset is usable, so check the directory instead of a hardcoded list
    if args.mode != "pretrain":
        venus_root = project_root / "data/venus_x/scratch"
        if not (venus_root / args.venus_dataset).is_dir():
            available = sorted(d.name for d in venus_root.glob("VenusX_*") if d.is_dir())
            parser.error(
                f"--venus_dataset '{args.venus_dataset}' not found in data/venus_x/scratch; "
                f"available: {', '.join(available) if available else 'none, download a dataset first'}"
            )
    task = checkpoint["task"] if args.mode == "eval" else (
        "pretrain" if args.mode == "pretrain" else (
            "fragment" if args.venus_dataset.startswith("VenusX_Frag_") else "residue"
        )
    )
    if args.output_dir is None:
        args.output_dir = args.resume.parent if args.resume else project_root / "checkpoints" / (
            "pretrain" if task == "pretrain" else args.venus_dataset
        )
    if args.mode != "eval" and not args.resume and (args.output_dir / "latest.pt").exists():
        parser.error("Output already contains a run; use --resume or a different --output_dir")
    torch.manual_seed(args.seed)

    #loading model
    model_path = project_root / "models" / args.backbone
    backbone = None
    if args.backbone == "dinov2-small" :
        backbone = build_dino_backbone(model_path, args.backbone_init, args.seed,
                                       keep_positions = args.shuffle_keep_positions)

        #freezing backbone, optionally leaving layernorms trainable
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad = args.train_layernorm and "norm" in name

        patch_stats = (torch.load(model_path / "patch_stats.pt", weights_only=True)
                       if args.embedding_init == "patch_stats" else None)
        encoder = DinoProteinEncoder(
            backbone, adapter = args.adapter, adapter_kernel = args.adapter_kernel,
            encoder_dropout = args.encoder_dropout, position_encoding = args.position_encoding,
            no_backbone = args.no_backbone, patch_stats = patch_stats, exit_layer = args.exit_layer,
        )
    elif args.backbone == "minilm" :
        backbone = build_minilm_backbone(model_path, args.backbone_init, args.seed,
                                         keep_positions = args.shuffle_keep_positions)

        #option to freeze backbone  leaving layernorms trainable.
        #make sure to use LayerNorm with miniLM as dino path uses "norm" with lower case norm
        
        for name, parameter in backbone.named_parameters() :
            parameter.requires_grad = args.train_layernorm and "layernorm" in name.lower()

        word_stats = (torch.load(model_path / "word_stats.pt", weights_only = True)
                      if args.embedding_init == "word_stats" else None)
        encoder = MiniLMProteinEncoder(
            backbone, adapter = args.adapter, adapter_kernel = args.adapter_kernel,
            encoder_dropout = args.encoder_dropout, position_encoding = args.position_encoding,
            no_backbone = args.no_backbone, word_stats = word_stats, exit_layer = args.exit_layer,
        )
    elif args.backbone == "esm2_t30_150M_UR50D" :
        backbone = build_esm_backbone(model_path, args.backbone_init, args.seed)

        #esm norms are LayerNorm inside the blocks and emb_layer_norm_after at the end
        for name, parameter in backbone.named_parameters() :
            lowered = name.lower()
            parameter.requires_grad = args.train_layernorm and (
                "layernorm" in lowered or "layer_norm" in lowered)

        token_map, specials = esm_token_map(model_path)
        encoder = ESMProteinEncoder(
            backbone, token_map, specials, encoder_dropout = args.encoder_dropout,
            no_backbone = args.no_backbone, exit_layer = args.exit_layer,
        )
    elif args.backbone == "carp_cnn":
        encoder = CARPEncoder(encoder_dropout=args.encoder_dropout)
    elif args.backbone == "mlp":
        encoder = MLPEncoder(window_size=args.mlp_window_size, encoder_dropout=args.encoder_dropout)
    else :
        encoder = TinyTransformerEncoder(dim = args.tiny_dim, layers = args.tiny_layers,
                                         encoder_dropout = args.encoder_dropout)
    if checkpoint is not None and not args.resume:
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
    #stage 2 head only, like the paper's frozen encoders
    if args.freeze_encoder:
        encoder.requires_grad_(False)

    embedding_dim = encoder.output_dim

    #loading dataset and dataloader
    dataset,loader = None, None
    training_family_ids = None
    checkpoint_config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}

    if task == "pretrain" :  
        dataset = AlphaFoldDataset(
            Path(__file__).resolve().parents[2] / "data/alpha_db/pretrain_protein_sequences.jsonl", 
            checkpoint["config"]["limit"] if args.mode == "eval" else args.limit
        )
        if len(dataset) < 2:
            parser.error("Pretraining requires at least two proteins")
        if args.resume or args.mode == "eval":
            split_config = checkpoint["config"]
            if len(dataset) != split_config["dataset_size"]:
                parser.error("AlphaFold record count differs from the checkpoint")
            train_dataset = Subset(dataset, split_config["train_indices"])
            valid_dataset = Subset(dataset, split_config["valid_indices"])
        else:
            valid_size = min(len(dataset) - 1, max(1, int(len(dataset) * args.valid_fraction)))
            train_dataset, valid_dataset = random_split(
                dataset, [len(dataset) - valid_size, valid_size],
                generator=torch.Generator().manual_seed(args.data_seed),
            )
        checkpoint_config.update({
            "dataset_size": len(dataset), "train_indices": list(train_dataset.indices),
            "valid_indices": list(valid_dataset.indices),
        })
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=dataset.collate_proteins,
        )
        valid_loader = DataLoader(
            valid_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=dataset.collate_proteins,
        )
        if args.mode == "eval":
            test_loader = valid_loader

        # module dictionary for pre train prediction heads 
        # ss8 has dim = 8 for 8 possible ss8 values 
        # rsa has dim = 1 for a float representing solvent accessibility 
        # ca_xyz is dim = 3 for 3 dim 
        heads = nn.ModuleDict({ 
            "ss8" : nn.Linear(embedding_dim, 8), 
            "rsa" : nn.Sequential(
                nn.Linear(embedding_dim, 1),
                nn.Sigmoid()
            ), 
            "ca_xyz" : nn.Linear(embedding_dim, 3)
        })

    elif args.mode == "train":
        project_root = Path(__file__).resolve().parents[2]
        dataset_dir = (
            project_root / "data/venus_x/scratch" / args.venus_dataset
        )

        task = (
            "fragment"
            if args.venus_dataset.startswith("VenusX_Frag_")
            else "residue"
        )

        train_dataset = VenusXDataset(
            dataset_dir / "train.csv",
            task=task,
            limit=args.limit,
            subset_seed=args.data_seed if args.train_subset == "random" else None,
        )
        valid_dataset = VenusXDataset(
            dataset_dir / "valid.csv",
            task=task,
            limit=args.valid_limit,
            subset_seed=args.data_seed, #random seeded rows instead of the first ones
        )

        sampler = None
        if args.family_balanced_sampling:
            families = [row["interpro_id"] for row in train_dataset.records]
            counts = Counter(families)
            weights = [1.0 / math.sqrt(counts[family]) for family in families]
            sampler = WeightedRandomSampler(
                weights, num_samples=len(train_dataset), replacement=True
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            collate_fn=train_dataset.collate_proteins,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=valid_dataset.collate_proteins,
        )

        num_classes = 2
        if task == "fragment":
            # Read the full label vocabulary even when --limit selects a subset.
            with open(dataset_dir / "train.csv", newline="") as file:
                num_classes = 1 + max(int(row["interpro_label"]) for row in csv.DictReader(file))
            training_family_ids = {int(row["interpro_label"]) for row in train_dataset.records}
        checkpoint_config["num_classes"] = num_classes

        heads = make_venus_heads(task, embedding_dim, num_classes, args.residue_head_hidden)


    elif args.mode == "eval" :  
        project_root = Path(__file__).resolve().parents[2]
        dataset_dir = (
            project_root / "data/venus_x/scratch" / args.venus_dataset
        )

        task = (
            "fragment"
            if args.venus_dataset.startswith("VenusX_Frag_")
            else "residue"
        )

        test_dataset = VenusXDataset(
            dataset_dir / f"{args.eval_split}.csv",
            task=task,
            limit=args.limit,
            subset_seed=args.data_seed, #limit acts as a seeded random test subset
        )
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=test_dataset.collate_proteins,
        )
        heads = make_venus_heads(
            task, embedding_dim, checkpoint["config"]["num_classes"], args.residue_head_hidden,
        )
        training_family_ids = set(checkpoint["training_family_ids"]) if task == "fragment" else None

        
    else:
        pass

    if args.mode == "eval":
        heads.load_state_dict(checkpoint["heads_state_dict"])
        if args.dump_attention:
            #attention diagnostics on the first n proteins of the eval split
            stats = AttentionStats(args.exit_layer or backbone.config.num_hidden_layers,
                                   backbone.config.num_attention_heads)
            encoder.to(args.device).eval()
            seen = 0
            with torch.no_grad():
                for batch in tqdm(test_loader, desc="Attention", leave=False):
                    encoder(batch["token_ids"].to(args.device), batch["attention_mask"].to(args.device),
                            attention_callback=stats)
                    seen += len(batch["uids"])
                    if seen >= args.dump_attention:
                        break
            output = args.checkpoint.parent / f"attention_{args.eval_split}.json"
            output.write_text(json.dumps(stats.summary(), indent=2))
            print(f"wrote {output}")
        metrics = evaluate(
            encoder, heads, test_loader, task, args.device, training_family_ids, loss_weights,
            threshold=args.threshold,
        )
        print(json.dumps(metrics, indent=2, allow_nan=False))
    else:
        train(
            encoder, heads, train_loader, valid_loader, task, args.device, args.epochs, args.lr,
            output_dir=args.output_dir, loss_weights=loss_weights,
            scheduler_name=args.scheduler, min_lr=args.min_lr,
            training_family_ids=training_family_ids, checkpoint_config=checkpoint_config,
            resume_checkpoint=checkpoint if args.resume else None,
            threshold=args.threshold,
            focal_gamma=args.focal_gamma,
        )
