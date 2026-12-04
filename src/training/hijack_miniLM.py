"""
MiniLM path for HIJACK. 

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

#Copied from hijack.py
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


#In BERT/ MiniLM the CLS token embedding is in the bert embedding table (not a lerarnable param like DINOv2)
#therefore we need to extract it directly 
CLS_TOKEN_ID = 101

def build_minilm_backbone(model_path, init, seed, keep_positions = False) :
    # mirror of build_dino_backbone
    # MiniLM has no layer_scale, no mask_token and no patch_embeddings.
    pretrained = AutoModel.from_pretrained(model_path, local_files_only = True)
    if init == "pretrained" :
        return pretrained
    if init == "shuffled" :
        #permute values within each tensor and keep norms and the input embeddings as pretrained
        generator = torch.Generator().manual_seed(seed)
        keep = ("LayerNorm", "word_embeddings", "token_type_embeddings")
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
    #fork so the backbone draw doesn't shift the rng for embeddings and head
    with torch.random.fork_rng(devices = []) :
        torch.manual_seed(seed)
        backbone = AutoModel.from_config(pretrained.config)
    if init == "random_ls" :
        #random weights but pretrained layer norms
        source = dict(pretrained.named_parameters())
        with torch.no_grad() :
            for name, parameter in backbone.named_parameters() :
                if "LayerNorm" in name :
                    parameter.copy_(source[name])
    return backbone


class MiniLMProteinEncoder(nn.Module) :
    # adapter wrapper for the MiniLM backbone, same as DinoProteinEncoder
    def __init__(self, backbone, max_length = 1022, adapter = None, adapter_kernel = 9,
                 encoder_dropout = 0.0, position_encoding = "learned", no_backbone = False,
                 word_stats = None, exit_layer = None) :
        # take in the frozen backbone and max protein arguments
        super().__init__()
        self.backbone = None if no_backbone else backbone
        dim = backbone.config.hidden_size
        self.output_dim = dim

        self.exit_layer = exit_layer
        self.output_dropout = nn.Dropout(p = encoder_dropout)

        self.input_adapter = None
        if adapter :
            if adapter == "mlp" :
                self.input_adapter = MLPAdapter(dim = dim)
            elif adapter == "conv" :
                self.input_adapter = ConvAdapter(dim = dim, kernel = adapter_kernel)

        #match the trainable surface to DINOv2 path so comparison is purely about the frozen weights        
        self.residue_embedding = nn.Embedding(22, dim, padding_idx = 0)
        self.position_embedding = nn.Embedding(max_length, dim)

        nn.init.normal_(self.residue_embedding.weight, std = 0.02)
        nn.init.normal_(self.position_embedding.weight, std = 0.02)

        if word_stats is not None :
            #draw residue tokens from the distribution of bert word embeddings
            #language analogue of patch_stats on the dino arm
            covariance = word_stats["covariance"] + 1e-5 * torch.eye(dim)
            distribution = torch.distributions.MultivariateNormal(word_stats["mean"],
                                                                  covariance_matrix = covariance)
            with torch.no_grad() :
                self.residue_embedding.weight[1:] = distribution.sample((21,))

        if position_encoding in ("sinusoidal", "miniLM1d") :
            if position_encoding == "sinusoidal" :
                table = sinusoidal_table(max_length, dim)
                #match the initial scale of the learned position embeddings
                table *= 0.02 / table.std(unbiased = False)
            else :
                #bert initially has 512 learned positions, we need to stretch to max_length
                #so as to extend the learned positional embeddings
                source = backbone.embeddings.position_embeddings.weight.detach()
                table = F.interpolate(source.t().unsqueeze(0), size = max_length,
                                      mode = "linear", align_corners = False).squeeze(0).t()
            with torch.no_grad() :
                self.position_embedding.weight.copy_(table)
            self.position_embedding.weight.requires_grad_(False)

        #use no grad to reset padding token (first one in embedding layer) to 0
        with torch.no_grad() :
            self.residue_embedding.weight[0].zero_()

    def forward(self, token_ids, attention_mask, attention_callback = None) :
        length = token_ids.shape[1]
        if length > self.position_embedding.num_embeddings :
            raise ValueError("Sequence exceeds the configured maximum length")
        #initialize positions vector
        positions = torch.arange(length, device = token_ids.device)

        residues = self.residue_embedding(token_ids)
        if self.input_adapter is not None :
            residues = residues + self.input_adapter(residues, attention_mask)
        residues = residues + self.position_embedding(positions)
        if self.backbone is None :
            return self.output_dropout(residues)

        embeddings = self.backbone.embeddings
        #bert has no cls_token parameter, so we need to build the cls vector like how bert would: 
        #word embedding of [CLS] plus position 0
        cls = embeddings.word_embeddings.weight[CLS_TOKEN_ID] + embeddings.position_embeddings.weight[0]
        cls = cls.view(1, 1, -1).expand(token_ids.shape[0], -1, -1)
        inputs = torch.cat([cls, residues], dim = 1) #concat cls to front of each sequence

        #bert adds a segment embedding to every token; we only ever have segment 0,
        #but the frozen blocks were trained with it present
        inputs = inputs + embeddings.token_type_embeddings.weight[0]

        valid = attention_mask.to(device = inputs.device, dtype = torch.bool)

        # create CLS tokens to add to mask
        cls_valid = torch.ones(
            inputs.shape[0], 1, dtype = torch.bool, device = inputs.device
        )

        #add CLS token to each sequence shape is now B, L + 1, ...
        valid = torch.cat([cls_valid, valid], dim = 1)

        #important!!! DINOv2  is pre-layer norm so every block norms its own input, 
        #bert is post-layer norm so it expectst that the inputs already went through the 
        #embeddinh layer norm. 
        inputs = embeddings.LayerNorm(inputs)

        #bert wants an additive float mask (0 keep, large negative pad)
        extended = self.backbone.get_extended_attention_mask(valid, inputs.shape[:2])

        self.backbone.eval()
        outputs = inputs

        #unlike DINOv2, bert layers natively accept a mask so we don't need to add a masked_bert_layer
        #still loop to keep exit_layer and attention call back working the same way they do for DINOv2
        want_attention = attention_callback is not None
        for index, layer in enumerate(self.backbone.encoder.layer[:self.exit_layer]) :
            result = layer(outputs, attention_mask = extended, output_attentions = want_attention)
            outputs = result[0]
            if want_attention :
                attention_callback(index, result[1], valid)

        outputs = outputs[:, 1:]

        # Clear padded outputs for convenience
        return self.output_dropout(outputs)
