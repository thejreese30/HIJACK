"""
ESM-2 path for HIJACK.

Unlike the dino and minilm arms this one invents no residue embedding table: ESM's
vocabulary already contains amino acids, so residues run through its own embeddings
and its rotary positions. That is ESM used the way VenusX uses it, which is what the
parameter and compute comparison needs.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

#hijack ids are 0 pad, 1..20 for ACDEFGHIKLMNPQRSTVWY, 21 unknown
HIJACK_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def esm_token_map(model_path) :
    #lookup from hijack residue ids into esm's vocabulary
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only = True)
    table = torch.full((22,), tokenizer.unk_token_id, dtype = torch.long)
    table[0] = tokenizer.pad_token_id
    for index, amino_acid in enumerate(HIJACK_ALPHABET, start = 1) :
        table[index] = tokenizer.convert_tokens_to_ids(amino_acid)
    specials = {"cls": tokenizer.cls_token_id, "eos": tokenizer.eos_token_id,
                "pad": tokenizer.pad_token_id}
    return table, specials


def build_esm_backbone(model_path, init, seed) :
    #no pooling layer or we carry a randomly initialised pooler we never use
    pretrained = AutoModel.from_pretrained(model_path, local_files_only = True,
                                           add_pooling_layer = False)
    if init == "pretrained" :
        return pretrained
    if init == "shuffled" :
        #norms only, and deliberately NOT word_embeddings: esm's token table is the
        #residue representation itself, so keeping it would leave the whole learned
        #amino acid encoding sitting inside the control
        generator = torch.Generator().manual_seed(seed)
        keep = ("LayerNorm", "layer_norm")
        with torch.no_grad() :
            for name, parameter in pretrained.named_parameters() :
                if any(key in name for key in keep) :
                    continue
                flat = parameter.flatten()
                permutation = torch.randperm(flat.numel(), generator = generator)
                parameter.copy_(flat[permutation].view_as(parameter))
        return pretrained
    #fork so the backbone draw doesn't shift the rng for the head
    with torch.random.fork_rng(devices = []) :
        torch.manual_seed(seed)
        backbone = AutoModel.from_config(pretrained.config, add_pooling_layer = False)
    if init == "random_ls" :
        #random weights but pretrained norms
        source = dict(pretrained.named_parameters())
        with torch.no_grad() :
            for name, parameter in backbone.named_parameters() :
                if "LayerNorm" in name or "layer_norm" in name :
                    parameter.copy_(source[name])
    return backbone


class ESMProteinEncoder(nn.Module) :
    #same call signature as DinoProteinEncoder so the training loop needs no changes
    def __init__(self, backbone, token_map, specials, max_length = 1022,
                 encoder_dropout = 0.0, no_backbone = False, exit_layer = None) :
        super().__init__()
        self.backbone = backbone
        self.no_backbone = no_backbone
        self.output_dim = backbone.config.hidden_size
        self.max_length = max_length
        self.exit_layer = exit_layer
        self.output_dropout = nn.Dropout(p = encoder_dropout)
        self.register_buffer("token_map", token_map, persistent = False)
        self.cls_id, self.eos_id, self.pad_id = specials["cls"], specials["eos"], specials["pad"]

    def forward(self, token_ids, attention_mask, attention_callback = None) :
        if token_ids.shape[1] > self.max_length :
            raise ValueError("Sequence exceeds the configured maximum length")
        if attention_callback is not None :
            raise NotImplementedError(
                "attention dumping is not wired for the esm path; transformers 4.57 returns "
                "layer attentions differently and a silently empty dump would be worse")

        valid = attention_mask.to(device = token_ids.device, dtype = torch.bool)
        lengths = valid.sum(dim = 1)
        batch, length = token_ids.shape

        #esm wants cls, the residues, then eos at each sequence's own end before its padding
        ids = token_ids.new_full((batch, length + 2), self.pad_id)
        ids[:, 0] = self.cls_id
        ids[:, 1:length + 1] = self.token_map[token_ids]
        ids[torch.arange(batch, device = ids.device), lengths + 1] = self.eos_id
        index = torch.arange(length + 2, device = ids.device)
        mask = index[None, :] <= (lengths + 1)[:, None]

        self.backbone.eval()
        if self.no_backbone :
            #control with no mixing at all: esm's token embeddings straight out
            embeddings = self.backbone.embeddings(input_ids = ids, attention_mask = mask)
            return self.output_dropout(embeddings[:, 1:length + 1])

        if self.exit_layer is None :
            #library forward handles rotary, masking, token_dropout rescaling and the final norm
            outputs = self.backbone(input_ids = ids, attention_mask = mask).last_hidden_state
        else :
            outputs = self.backbone.embeddings(input_ids = ids, attention_mask = mask)
            extended = self.backbone.get_extended_attention_mask(mask, ids.shape)
            for layer in self.backbone.encoder.layer[:self.exit_layer] :
                outputs = layer(outputs, attention_mask = extended)[0]
            outputs = self.backbone.encoder.emb_layer_norm_after(outputs)

        #residues sit at 1..length; the eos of a short sequence lands in a padded slot
        return self.output_dropout(outputs[:, 1:length + 1])
